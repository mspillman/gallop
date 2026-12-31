"""Particle-count throughput probing and standalone auto-population selection.

The module owns the device-side measurement path for opt-in automatic particle
population tuning. It reuses the real local-optimiser configuration, input
preparation, forward/backward step, loss, restraint, preferred-orientation,
profile and backend dispatch path, then predicts the local-optimisation phase
time from the measured median per-local-step time; PSO-update overhead is not
modelled because it is negligible for the per-local-step objective. Candidate
peak memory is recorded as the incremental peak above the pre-candidate
allocation baseline, including preparation, warm-up and timed steps;
per-step wall timing brackets each step with explicit device synchronisation so
host dispatch overhead is included in the measured step duration.

Public integration surface:

* :func:`validate_particle_tuning_context` rejects CPU and multi-GPU contexts
  with :class:`ParticleTuningValidationError` before any probe or cache work.
* :func:`generate_particle_candidates` builds a bounded, log-spaced candidate
  list of totals that are positive multiples of fixed ``swarm_size``,
  independent of the configured manual ``n_swarms``.
* :func:`probe_particle_throughput` measures an explicit or generated candidate
  set with warm-up, explicit device synchronisation, robust median step timing,
  incremental peak-memory capture, OOM handling and time/memory/plateau stop
  rules.
* :func:`tune_particle_count` wraps the probe with the schema-versioned tuning
  cache, plateau selection, whole-swarm selection and a clean manual fallback.
  Automatic population tuning selects the number of swarms while keeping
  particles per swarm fixed.
  Callers supply the cache directory (for example a workspace tuning folder).

Auto probing requires a single CUDA device. The configured structure must
already carry its PXRD data, Z-matrices and any restraints, matching the
structure prepared by the run orchestrator. Probe functions preserve
PyTorch/NumPy/Python random state so probing cannot alter subsequent
optimisation trajectories.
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
    MIN_SELECTION_SAMPLES,
    SELECTION_ALGORITHM_VERSION,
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
    select_best_candidate,
)

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal

logger = logging.getLogger(__name__)

DEFAULT_PROBE_WARMUP_STEPS = 3
DEFAULT_PROBE_TIMED_STEPS = 15
DEFAULT_PROBE_REPEATS = 3
DEFAULT_PROBE_MAX_CANDIDATES = 20
DEFAULT_PROBE_PLATEAU_GAIN = 0.03
DEFAULT_PROBE_PLATEAU_CONFIRMATIONS = 3
DEFAULT_PROBE_MIN_CANDIDATES = 5
DEFAULT_PROBE_MIN_SAMPLES = 3
CANDIDATE_GENERATOR_VERSION = "whole-swarm-grid-v2"
PROBE_PREDICTION_SCOPE = "local_optimisation_phase"

_CACHE_LAYER = "particle_count_swarms"
_CACHE_PAYLOAD_VERSION = 5
PARTICLE_CACHE_PAYLOAD_VERSION = _CACHE_PAYLOAD_VERSION
_TIME_BUDGET_FAILURE = "probe time budget exhausted"
_MEMORY_BUDGET_FAILURE = "peak memory exceeds configured memory budget"
_LOW_SAMPLE_FAILURE = "insufficient timed samples"
# Memory budget and OOM stops depend on transient free device memory, which is
# not part of the cache key, so those truncated sweeps must never be reused.
_CACHEABLE_STOP_REASONS = frozenset({"completed", "plateau"})


def _is_cacheable_stop_reason(stop_reason: str | None) -> bool:
    """Return whether a probe stop reason represents a complete cacheable sweep."""
    return stop_reason is not None and stop_reason in _CACHEABLE_STOP_REASONS


class ParticleTuningValidationError(ValueError):
    """Raised when automatic particle tuning is requested in an unsupported context."""


class ProbeStopReason(StrEnum):
    """Reason the candidate sweep stopped probing."""

    COMPLETED = "completed"
    PLATEAU = "plateau"
    MEMORY_BUDGET = "memory_budget"
    OUT_OF_MEMORY = "out_of_memory"
    TIME_BUDGET = "time_budget"
    INSUFFICIENT_SAMPLES = "insufficient_samples"
    CANDIDATE_ERROR = "candidate_error"


@dataclass(frozen=True, slots=True)
class ParticleProbeResult:
    """Summary-only result of measuring a sequence of particle-count candidates.

    Attributes:
        measurements: Candidate measurements in probe order, including failed
            candidates with their failure reasons.
        swarm_size: Fixed particles per swarm used for every candidate.
        n_local_iterations: Configured local-optimiser steps per GALLOP
            iteration used for local-phase iteration-time predictions.
        device: Resolved CUDA device string used for the probe.
        gpu_name: Device name reported by PyTorch, when available.
        stop_reason: Why candidate probing stopped.
        elapsed_seconds: Wall-clock duration of the probe sweep.
        memory_budget_bytes: Effective incremental memory budget, when known.
        candidate_particles: Candidate totals actually attempted or queued;
            every total is a positive multiple of ``swarm_size``.
        probe_triton_block_s: Sample block size used while probing.
        probe_intensity_blocks: Intensity CUDA kernel block tuple used while
            probing.
        probe_fast_trig: Intensity fast-trig mode used while probing.
    """

    measurements: tuple[CandidateMeasurement, ...]
    swarm_size: int
    n_local_iterations: int
    device: str
    gpu_name: str | None
    stop_reason: ProbeStopReason
    elapsed_seconds: float
    memory_budget_bytes: int | None = None
    candidate_particles: tuple[int, ...] = ()
    probe_triton_block_s: int | None = None
    probe_intensity_blocks: tuple[int, int, int, int] | None = None
    probe_fast_trig: bool | None = None


@dataclass(frozen=True, slots=True)
class _CandidateProbeOutcome:
    """One candidate measurement produced by the probe measurement callback."""

    measurement: CandidateMeasurement
    step_times_seconds: tuple[float, ...] = ()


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
    swarm_size: int,
    *,
    max_particles: int | None = None,
    max_candidates: int = DEFAULT_PROBE_MAX_CANDIDATES,
) -> tuple[int, ...]:
    """Generate a bounded, sorted, de-duplicated whole-swarm candidate grid.

    Every returned total is a positive integer multiple of the fixed
    ``swarm_size``. The base grid is the fixed whole-swarm sequence
    ``1, 2, 4, 5, 8, 10, 16, 20, 32, 40, 64, 80, 128, 160, ...`` scaled by
    ``swarm_size`` and is independent of the configured manual ``n_swarms``.
    The largest whole-swarm multiple at or below ``max_particles`` is added
    when it satisfies the user bound.

    Args:
        swarm_size: Fixed positive particles per PSO swarm.
        max_particles: Optional user maximum total particle count; ``None`` has
            no user cap.
        max_candidates: Maximum number of base grid candidates to emit.

    Returns:
        Sorted tuple of candidate total particle counts within
        ``[swarm_size, max_particles]``; empty when ``max_particles`` is
        smaller than ``swarm_size``.

    Raises:
        ValueError: If ``swarm_size``, ``max_particles`` or ``max_candidates``
            is non-positive.
    """
    _require_positive_int("swarm_size", swarm_size)
    _require_positive_int("max_candidates", max_candidates)
    if max_particles is not None:
        _require_positive_int("max_particles", max_particles)
        if max_particles < swarm_size:
            return ()
    swarm_counts: list[int] = []
    power_of_two = 1
    five_times_power = 5
    for _ in range(max_candidates):
        if power_of_two < five_times_power:
            swarm_counts.append(power_of_two)
            power_of_two *= 2
        else:
            swarm_counts.append(five_times_power)
            five_times_power *= 2
    raw: list[int] = []
    for count in swarm_counts:
        total = count * swarm_size
        if max_particles is not None and total > max_particles:
            break
        raw.append(total)
    if max_particles is not None:
        capped = (max_particles // swarm_size) * swarm_size
        if capped >= swarm_size and capped not in raw:
            raw.append(capped)
    return tuple(sorted(set(raw)))


def probe_particle_throughput(
    structure: Crystal,
    settings: Settings,
    *,
    candidates: Sequence[int] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    n_reflections: int | None = None,
    profile: bool = False,
    step: int = 1,
    learning_rate: float | None = None,
    warmup_steps: int = DEFAULT_PROBE_WARMUP_STEPS,
    timed_steps: int = DEFAULT_PROBE_TIMED_STEPS,
    probe_repeats: int = DEFAULT_PROBE_REPEATS,
    probe_triton_block_s: int | None = None,
    probe_intensity_blocks: tuple[int, int, int, int] | None = None,
    probe_fast_trig: bool | None = None,
    probe_seconds: float | None = None,
    max_particles: int | None = None,
    memory_fraction: float | None = None,
    plateau_gain_threshold: float = DEFAULT_PROBE_PLATEAU_GAIN,
    plateau_confirmations: int = DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
    min_candidates: int = DEFAULT_PROBE_MIN_CANDIDATES,
    min_timed_samples: int = DEFAULT_PROBE_MIN_SAMPLES,
) -> ParticleProbeResult:
    """Measure per-local-step throughput for candidate total particle counts.

    Each candidate runs the real local-optimiser step path (configuration,
    prepared inputs, geometry, intensities, chi-square, optional preferred
    orientation/profile, restraints, loss, backward pass, host minimum sync and
    optimiser step). Compilation and allocator warm-up happen outside timing;
    each timed step is bracketed by explicit device synchronisation and the
    median wall duration defines per-local-step throughput
    ``candidate_particles / median_step_seconds``. Candidates with fewer than
    ``min_timed_samples`` timed samples are failed rather than selected.

    Args:
        structure: Prepared GALLOP structure with data, Z-matrices and any
            restraints already attached.
        settings: Frozen optimiser/PSO/backend settings.
        candidates: Optional explicit candidate total particle counts. Every
            candidate must be a positive multiple of ``settings.swarm_size``;
            when omitted, :func:`generate_particle_candidates` builds the fixed
            whole-swarm grid.
        device: Optional single CUDA device override.
        dtype: Floating-point dtype used by the local optimiser.
        n_reflections: Optional reflection subset size.
        profile: Whether to use profile chi-squared.
        step: Profile sampling step used with ``profile``.
        learning_rate: Optional explicit learning rate; defaults to
            ``settings.lr``.
        warmup_steps: Number of unmeasured warm-up optimiser steps per candidate.
        timed_steps: Maximum number of measured optimiser steps per candidate.
        probe_repeats: Number of independent measurement passes over the
            plateau-selected candidate sequence; defaults to 3. Alternate
            passes run in reverse order and all timed samples are combined
            per candidate.
        probe_seconds: Total probe time budget; defaults to
            ``settings.auto_probe_seconds``.
        max_particles: Optional user maximum total particle count; defaults to
            ``settings.auto_max_particles`` where ``0`` means no limit. A
            positive cap must be at least ``swarm_size``.
        memory_fraction: Fraction of free device memory usable for one
            candidate; defaults to ``settings.auto_memory_fraction``.
        plateau_gain_threshold: Relative throughput gain in ``[0, 1]`` that must
            be exceeded to reset the plateau confirmation streak. Gains at or
            below this fraction count as non-improving confirmations, so a
            later jump above the threshold still resets the streak and is
            probed.
        plateau_confirmations: Number of consecutive non-improving candidates
            required before a plateau stop.
        min_candidates: Minimum number of successful candidates before a
            plateau stop is allowed.
        min_timed_samples: Minimum timed samples required for a usable
            candidate measurement; must be at least
            :data:`gallop.tuning.MIN_SELECTION_SAMPLES` and no larger than
            ``timed_steps``.

    Returns:
        Summary-only :class:`ParticleProbeResult` with candidate measurements,
        stop reason, memory budget and probe CUDA kernel block configuration.

    Raises:
        ParticleTuningValidationError: If the device context is not a single
            CUDA device.
        ValueError: If probe options are invalid or explicit candidates are
            non-positive or not whole-swarm multiples.
    """
    resolved_device = validate_particle_tuning_context(settings, device)
    swarm_size = _require_positive_int("swarm_size", int(settings.swarm_size))
    effective_probe_seconds = _resolve_probe_seconds(settings, probe_seconds)
    effective_max_particles = _resolve_max_particles(
        settings, max_particles, swarm_size=swarm_size
    )
    effective_memory_fraction = _resolve_memory_fraction(settings, memory_fraction)
    _validate_probe_options(
        warmup_steps=warmup_steps,
        timed_steps=timed_steps,
        probe_repeats=probe_repeats,
        probe_seconds=effective_probe_seconds,
        memory_fraction=effective_memory_fraction,
        plateau_gain_threshold=plateau_gain_threshold,
        plateau_confirmations=plateau_confirmations,
        min_candidates=min_candidates,
        min_timed_samples=min_timed_samples,
        n_local_iterations=settings.n_LO_iters,
    )
    candidate_particles = _resolve_candidate_list(
        candidates,
        swarm_size=swarm_size,
        max_particles=effective_max_particles,
    )
    probe_triton_block_s, probe_intensity_blocks, probe_fast_trig = (
        _probe_triton_config_for(
            settings,
            block_s=probe_triton_block_s,
            blocks=probe_intensity_blocks,
            fast_trig=probe_fast_trig,
        )
    )
    _clear_cuda_cache()
    free_bytes = _cuda_free_memory(resolved_device)
    memory_budget_bytes = (
        None if free_bytes is None else int(free_bytes * effective_memory_fraction)
    )
    start = time.monotonic()
    deadline = start + effective_probe_seconds

    outcome_history: dict[int, list[_CandidateProbeOutcome]] = {}

    def measure(candidate: int) -> _CandidateProbeOutcome:
        """Run one real candidate measurement on the resolved CUDA device."""
        outcome = _measure_real_candidate(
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
            min_timed_samples=min_timed_samples,
            deadline=deadline,
            memory_budget_bytes=memory_budget_bytes,
            intensity_block_sizes=probe_intensity_blocks,
            intensity_fast_trig=probe_fast_trig,
        )
        outcome_history.setdefault(candidate, []).append(outcome)
        return outcome

    with _preserve_rng_state():
        measurements, stop_reason = _probe_candidates(
            candidate_particles,
            measure=measure,
            deadline=deadline,
            clock=time.monotonic,
            memory_budget_bytes=memory_budget_bytes,
            plateau_gain_threshold=plateau_gain_threshold,
            plateau_confirmations=plateau_confirmations,
            min_candidates=min_candidates,
            warmup_steps=warmup_steps,
            min_timed_samples=min_timed_samples,
        )
        if probe_repeats > 1 and _is_cacheable_stop_reason(stop_reason.value):
            repeat_candidates = tuple(
                measurement.candidate
                for measurement in measurements
                if measurement.succeeded
            )
            repeat_failed = False
            for pass_index in range(1, probe_repeats):
                order = (
                    tuple(reversed(repeat_candidates))
                    if pass_index % 2 == 1
                    else repeat_candidates
                )
                for candidate in order:
                    if deadline is not None and time.monotonic() >= deadline:
                        stop_reason = ProbeStopReason.TIME_BUDGET
                        repeat_failed = True
                        break
                    outcome = measure(candidate)
                    if outcome.measurement.succeeded:
                        continue
                    failure_reason = (outcome.measurement.failure_reason or "").lower()
                    if "out of memory" in failure_reason:
                        stop_reason = ProbeStopReason.OUT_OF_MEMORY
                    elif "memory budget" in failure_reason:
                        stop_reason = ProbeStopReason.MEMORY_BUDGET
                    elif "time budget" in failure_reason:
                        stop_reason = ProbeStopReason.TIME_BUDGET
                    elif _LOW_SAMPLE_FAILURE in failure_reason:
                        stop_reason = ProbeStopReason.INSUFFICIENT_SAMPLES
                    else:
                        stop_reason = ProbeStopReason.CANDIDATE_ERROR
                    repeat_failed = True
                    break
                if repeat_failed:
                    break
            if not repeat_failed:
                measurements = tuple(
                    _combine_repeat_outcomes(
                        measurement.candidate,
                        outcome_history[measurement.candidate],
                        settings,
                    )
                    for measurement in measurements
                )
    elapsed_seconds = max(0.0, time.monotonic() - start)
    gpu_name: str | None
    try:
        gpu_name = str(_gpu_metadata(resolved_device)["name"])
    except Exception:
        gpu_name = None
    return ParticleProbeResult(
        measurements=measurements,
        swarm_size=swarm_size,
        n_local_iterations=int(settings.n_LO_iters),
        device=str(resolved_device),
        gpu_name=gpu_name,
        stop_reason=stop_reason,
        elapsed_seconds=elapsed_seconds,
        memory_budget_bytes=memory_budget_bytes,
        candidate_particles=candidate_particles,
        probe_triton_block_s=probe_triton_block_s,
        probe_intensity_blocks=probe_intensity_blocks,
        probe_fast_trig=probe_fast_trig,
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
    probe_repeats: int = DEFAULT_PROBE_REPEATS,
    probe_triton_block_s: int | None = None,
    probe_intensity_blocks: tuple[int, int, int, int] | None = None,
    probe_fast_trig: bool | None = None,
    probe_seconds: float | None = None,
    plateau_gain_threshold: float = DEFAULT_PROBE_PLATEAU_GAIN,
    plateau_confirmations: int = DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
    min_candidates: int = DEFAULT_PROBE_MIN_CANDIDATES,
    min_timed_samples: int = DEFAULT_PROBE_MIN_SAMPLES,
) -> ParticleTuningResult:
    """Resolve an automatic particle population using cache, probe or fallback.

    In ``manual`` mode the configured population (``settings.n_swarms *
    settings.swarm_size``) is returned with :class:`TuningSource.MANUAL`
    provenance without touching the CUDA device or cache. In
    ``auto_throughput`` mode the configured ``n_swarms`` value is irrelevant:
    the fixed whole-swarm grid, cache key and selection are independent of it.
    The function reads a valid cache entry when available unless
    ``force_refresh`` is true, otherwise probes candidate totals that are whole
    multiples of the fixed ``settings.swarm_size``, repeats the measured
    candidate sequence across ``probe_repeats`` passes (alternating order) and
    selects the candidate with the highest combined measured per-local-step
    throughput (argmax). Unsupported devices (CPU or multi-GPU) and
    any probe/runtime failure return a bounded manual population with
    :class:`TuningSource.FALLBACK` and a reason instead of raising; fallbacks
    clamp the configured population to the largest whole-swarm multiple at or
    below a positive ``auto_max_particles`` cap. Partial or truncation-dependent
    probes (time budget, insufficient samples, candidate error, memory budget
    or out-of-memory stops) are never cached or reused.

    Args:
        structure: Prepared GALLOP structure with data, Z-matrices and any
            restraints already attached.
        settings: Frozen optimiser/PSO/backend settings; ``particle_count_mode``
            determines manual versus automatic resolution.
        cache_dir: Caller-supplied tuning cache directory; when ``None`` no
            cache entry is read or written.
        candidates: Optional explicit candidate total particle counts, each a
            positive multiple of ``settings.swarm_size``.
        requested_n_swarms: Configured manual/fallback number of PSO swarms;
            defaults to ``settings.n_swarms``. Ignored for automatic candidate
            generation, cache keys and selection.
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
        probe_repeats: Number of measurement passes over the candidate sequence;
            defaults to 3. Alternating passes reverse candidate order and all
            timed samples are combined per candidate.
        probe_seconds: Total probe time budget; defaults to
            ``settings.auto_probe_seconds``.
        plateau_gain_threshold: Relative throughput gain in ``[0, 1]`` that must
            be exceeded to reset the plateau confirmation streak.
        plateau_confirmations: Confirmed non-improving candidates required to stop.
        min_candidates: Minimum successful candidates before a plateau stop.
        min_timed_samples: Minimum timed samples per usable candidate; must be
            at least :data:`gallop.tuning.MIN_SELECTION_SAMPLES` and no larger
            than ``timed_steps``.

    Returns:
        :class:`ParticleTuningResult` carrying resolved effective particles,
        fixed particles per swarm and resolved swarm count, measurements,
        local-phase predicted time, per-step predicted throughput, memory and
        provenance. Never raises for unsupported devices, probe failure or
        empty candidate sets; invalid options or explicit candidate counts
        raise :class:`ValueError`.

    Raises:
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
    effective_probe_seconds = _resolve_probe_seconds(settings, probe_seconds)
    effective_max_particles = _resolve_max_particles(
        settings, max_particles=None, swarm_size=swarm_size
    )
    effective_memory_fraction = _resolve_memory_fraction(settings, memory_fraction=None)
    _validate_probe_options(
        warmup_steps=warmup_steps,
        timed_steps=timed_steps,
        probe_repeats=probe_repeats,
        probe_seconds=effective_probe_seconds,
        memory_fraction=effective_memory_fraction,
        plateau_gain_threshold=plateau_gain_threshold,
        plateau_confirmations=plateau_confirmations,
        min_candidates=min_candidates,
        min_timed_samples=min_timed_samples,
        n_local_iterations=int(settings.n_LO_iters),
    )
    effective_candidates = (
        None
        if candidates is None
        else _resolve_candidate_list(
            candidates,
            swarm_size=swarm_size,
            max_particles=effective_max_particles,
        )
    )
    try:
        resolved_device = validate_particle_tuning_context(settings, device)
    except ParticleTuningValidationError as exc:
        return _manual_result(
            resolved_requested_n_swarms,
            swarm_size,
            source=TuningSource.FALLBACK,
            requested_mode=requested_mode,
            fallback_reason=str(exc),
            max_particles=effective_max_particles,
        )
    cache_key: str | None = None
    try:
        cache_key_payload = _build_cache_key_payload(
            structure,
            settings,
            device=resolved_device,
            dtype=dtype,
            n_reflections=n_reflections,
            profile=profile,
            step=step,
            learning_rate=learning_rate,
            probe_seconds=effective_probe_seconds,
            warmup_steps=warmup_steps,
            timed_steps=timed_steps,
            probe_repeats=probe_repeats,
            probe_triton_block_s=probe_triton_block_s,
            probe_intensity_blocks=probe_intensity_blocks,
            probe_fast_trig=probe_fast_trig,
            plateau_gain_threshold=plateau_gain_threshold,
            plateau_confirmations=plateau_confirmations,
            min_candidates=min_candidates,
            min_timed_samples=min_timed_samples,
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
                    swarm_size=swarm_size,
                )
                if cached is not None:
                    return cached
        probe_result = probe_particle_throughput(
            structure,
            settings,
            candidates=effective_candidates,
            device=resolved_device,
            dtype=dtype,
            n_reflections=n_reflections,
            profile=profile,
            step=step,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            timed_steps=timed_steps,
            probe_repeats=probe_repeats,
            probe_triton_block_s=probe_triton_block_s,
            probe_intensity_blocks=probe_intensity_blocks,
            probe_fast_trig=probe_fast_trig,
            probe_seconds=effective_probe_seconds,
            max_particles=effective_max_particles,
            memory_fraction=effective_memory_fraction,
            plateau_gain_threshold=plateau_gain_threshold,
            plateau_confirmations=plateau_confirmations,
            min_candidates=min_candidates,
            min_timed_samples=min_timed_samples,
        )
    except Exception as exc:
        reason = f"particle throughput probe failed ({type(exc).__name__}: {exc})"
        return _manual_result(
            resolved_requested_n_swarms,
            swarm_size,
            source=TuningSource.FALLBACK,
            requested_mode=requested_mode,
            fallback_reason=reason,
            cache_key=cache_key,
            max_particles=effective_max_particles,
        )
    if probe_result.stop_reason is ProbeStopReason.CANDIDATE_ERROR:
        reason = _fallback_reason(probe_result)
        return _manual_result(
            resolved_requested_n_swarms,
            swarm_size,
            source=TuningSource.FALLBACK,
            requested_mode=requested_mode,
            fallback_reason=reason,
            measurements=probe_result.measurements,
            cache_key=cache_key,
            stop_reason=probe_result.stop_reason.value,
            probe_elapsed_seconds=probe_result.elapsed_seconds,
            probe_triton_block_s=probe_result.probe_triton_block_s,
            probe_intensity_blocks=probe_result.probe_intensity_blocks,
            probe_fast_trig=probe_result.probe_fast_trig,
            max_particles=effective_max_particles,
        )
    bounded_measurements = tuple(
        measurement
        for measurement in probe_result.measurements
        if effective_max_particles is None
        or measurement.candidate <= effective_max_particles
    )
    selected = select_best_candidate(bounded_measurements)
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
            stop_reason=probe_result.stop_reason.value,
            probe_elapsed_seconds=probe_result.elapsed_seconds,
            probe_triton_block_s=probe_result.probe_triton_block_s,
            probe_intensity_blocks=probe_result.probe_intensity_blocks,
            probe_fast_trig=probe_result.probe_fast_trig,
            max_particles=effective_max_particles,
        )
    if selected.candidate % swarm_size != 0:
        return _manual_result(
            resolved_requested_n_swarms,
            swarm_size,
            source=TuningSource.FALLBACK,
            requested_mode=requested_mode,
            fallback_reason=(
                f"selected candidate {selected.candidate} is not a whole multiple "
                f"of swarm_size {swarm_size}"
            ),
            measurements=probe_result.measurements,
            cache_key=cache_key,
            stop_reason=probe_result.stop_reason.value,
            probe_elapsed_seconds=probe_result.elapsed_seconds,
            probe_triton_block_s=probe_result.probe_triton_block_s,
            probe_intensity_blocks=probe_result.probe_intensity_blocks,
            probe_fast_trig=probe_result.probe_fast_trig,
            max_particles=effective_max_particles,
        )
    selected_particles = selected.candidate
    selected_n_swarms = derive_swarm_count(selected_particles, swarm_size)
    predicted_iteration_seconds = selected.predicted_iteration_seconds
    if predicted_iteration_seconds is None and selected.step_time_seconds is not None:
        predicted_iteration_seconds = predict_iteration_seconds(
            selected.step_time_seconds,
            int(settings.n_LO_iters),
        )
    predicted_throughput = selected.throughput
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
        stop_reason=probe_result.stop_reason.value,
        probe_elapsed_seconds=probe_result.elapsed_seconds,
        probe_triton_block_s=probe_result.probe_triton_block_s,
        probe_intensity_blocks=probe_result.probe_intensity_blocks,
        probe_fast_trig=probe_result.probe_fast_trig,
    )
    if cache is not None and _is_cacheable_stop_reason(result.stop_reason):
        try:
            cache.write(
                cache_key,
                _result_to_cache_payload(result, swarm_size=swarm_size),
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


def _resolve_max_particles(
    settings: Settings,
    max_particles: int | None,
    *,
    swarm_size: int,
) -> int | None:
    """Resolve the effective user particle cap, treating zero as unlimited."""
    value: Any = settings.auto_max_particles if max_particles is None else max_particles
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("max_particles must be a non-negative integer or None")
    if value > 0 and value < swarm_size:
        raise ValueError(
            f"max_particles must be 0 or at least swarm_size ({value} < {swarm_size})"
        )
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
    probe_repeats: int,
    probe_seconds: float,
    memory_fraction: float,
    plateau_gain_threshold: float,
    plateau_confirmations: int,
    min_candidates: int,
    min_timed_samples: int,
    n_local_iterations: int,
) -> None:
    """Validate probe step, budget, plateau and minimum-sample options."""
    _require_positive_int("warmup_steps", warmup_steps)
    _require_positive_int("timed_steps", timed_steps)
    _require_positive_int("probe_repeats", probe_repeats)
    _require_positive_int("n_LO_iters", n_local_iterations)
    _require_positive_int("plateau_confirmations", plateau_confirmations)
    _require_positive_int("min_candidates", min_candidates)
    _require_positive_int("min_timed_samples", min_timed_samples)
    if timed_steps < min_timed_samples:
        raise ValueError("timed_steps must be at least min_timed_samples")
    if min_timed_samples < MIN_SELECTION_SAMPLES:
        raise ValueError(
            "min_timed_samples must be at least MIN_SELECTION_SAMPLES "
            f"({MIN_SELECTION_SAMPLES})"
        )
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
    swarm_size: int,
    max_particles: int | None,
) -> tuple[int, ...]:
    """Resolve explicit swarm-multiple candidates or the fixed whole-swarm grid."""
    if candidates is None:
        return generate_particle_candidates(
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


def _bounded_fallback_population(
    requested_n_swarms: int,
    swarm_size: int,
    max_particles: int | None,
) -> tuple[int, str | None]:
    """Bound a fallback population by the positive user cap as whole swarms."""
    if max_particles is None:
        return requested_n_swarms, None
    requested_total = requested_n_swarms * swarm_size
    if requested_total <= max_particles:
        return requested_n_swarms, None
    capped_n_swarms = max_particles // swarm_size
    if capped_n_swarms < 1:
        return 1, (
            f"auto_max_particles {max_particles} is smaller than swarm_size "
            f"{swarm_size}; using the minimum one-swarm population "
            f"({swarm_size} particles) because no positive whole-swarm total "
            "fits the cap"
        )
    capped_total = capped_n_swarms * swarm_size
    return capped_n_swarms, (
        f"configured fallback population {requested_total} particles exceeds "
        f"auto_max_particles {max_particles}; clamped to {capped_total} particles "
        f"({capped_n_swarms} swarms x {swarm_size} particles per swarm)"
    )


def _manual_result(
    requested_n_swarms: int,
    swarm_size: int,
    *,
    source: TuningSource,
    requested_mode: str,
    fallback_reason: str | None,
    measurements: tuple[CandidateMeasurement, ...] = (),
    cache_key: str | None = None,
    stop_reason: str | None = None,
    probe_elapsed_seconds: float | None = None,
    probe_triton_block_s: int | None = None,
    probe_intensity_blocks: tuple[int, int, int, int] | None = None,
    probe_fast_trig: bool | None = None,
    max_particles: int | None = None,
) -> ParticleTuningResult:
    """Build a manual or capped fallback result keeping fixed ``swarm_size``."""
    effective_n_swarms = requested_n_swarms
    effective_reason = fallback_reason
    if source is TuningSource.FALLBACK:
        effective_n_swarms, cap_reason = _bounded_fallback_population(
            requested_n_swarms,
            swarm_size,
            max_particles,
        )
        if cap_reason is not None:
            effective_reason = (
                f"{fallback_reason}; {cap_reason}" if fallback_reason else cap_reason
            )
    return ParticleTuningResult(
        selected_particles=effective_n_swarms * swarm_size,
        provenance=TuningProvenance(
            source=source,
            cache_key=cache_key,
            fallback_reason=effective_reason,
            requested_mode=requested_mode,
        ),
        measurements=measurements,
        n_swarms=effective_n_swarms,
        selected_swarm_size=swarm_size,
        stop_reason=stop_reason,
        probe_elapsed_seconds=probe_elapsed_seconds,
        probe_triton_block_s=probe_triton_block_s,
        probe_intensity_blocks=probe_intensity_blocks,
        probe_fast_trig=probe_fast_trig,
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


def _resolve_probe_triton_config(
    settings: Settings,
    *,
    block_s: int | None = None,
    blocks: tuple[int, int, int, int] | None = None,
    fast_trig: bool | None = None,
) -> tuple[int, tuple[int, int, int, int], bool]:
    """Resolve the sample block and intensity CUDA kernel config for probing.

    Explicit overrides take precedence over settings/process defaults. Returns
    the sample block size, four-block intensity tuple and fast-trig mode the
    probe actually measures with, so provenance can record them and compare
    them with the run-resolved Triton configuration.
    """
    resolved_block_s = int(settings.triton_block_s) if block_s is None else block_s
    if (
        isinstance(resolved_block_s, bool)
        or not isinstance(resolved_block_s, int)
        or resolved_block_s <= 0
    ):
        raise ValueError("probe sample block size must be a positive integer")
    resolved_blocks = (128, 16, 128, 8)
    resolved_fast_trig = True
    try:
        from gallop.core.backends import state as backend_state

        module = backend_state.load_backend_module("intensities_triton")
        options = module.resolve_intensity_kernel_options()
        defaults = tuple(int(value) for value in options.blocks)
        if len(defaults) == 4:
            resolved_blocks = (defaults[0], defaults[1], defaults[2], defaults[3])
        resolved_fast_trig = bool(options.fast_trig)
    except Exception:
        logger.debug(
            "using documented intensity block defaults because the fused "
            "intensity module could not be queried",
            exc_info=True,
        )
    if blocks is not None:
        if len(blocks) != 4 or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in blocks
        ):
            raise ValueError(
                "probe intensity blocks must contain four positive integers"
            )
        resolved_blocks = (
            int(blocks[0]),
            int(blocks[1]),
            int(blocks[2]),
            int(blocks[3]),
        )
    if fast_trig is not None:
        resolved_fast_trig = bool(fast_trig)
    return resolved_block_s, resolved_blocks, resolved_fast_trig


def _probe_triton_config_for(
    settings: Settings,
    *,
    block_s: int | None = None,
    blocks: tuple[int, int, int, int] | None = None,
    fast_trig: bool | None = None,
) -> tuple[int, tuple[int, int, int, int], bool]:
    """Call the probe-config resolver with overrides only when supplied."""
    if block_s is None and blocks is None and fast_trig is None:
        return _resolve_probe_triton_config(settings)
    return _resolve_probe_triton_config(
        settings,
        block_s=block_s,
        blocks=blocks,
        fast_trig=fast_trig,
    )


def _build_probe_overrides(
    *,
    n_iterations: int,
    device: torch.device,
    dtype: torch.dtype,
    n_reflections: int | None,
    profile: bool,
    step: int,
    learning_rate: float | None,
    intensity_block_sizes: tuple[int, int, int, int] | None,
    intensity_fast_trig: bool | None,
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
        dw_annealing_boost=None,
        dw_annealing_final_boost=None,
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
        intensity_block_sizes=intensity_block_sizes,
        intensity_fast_trig=intensity_fast_trig,
    )


def _probe_initial_positions(
    structure: Crystal,
    settings: Settings,
    candidate: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return valid initial coordinates for torsion-shadowed probe candidates.

    Non-shadowed probes let ``prepare_run`` sample coordinates internally.
    Torsion shadowing requires explicit internal coordinates to build the
    shadow permutations, so a deterministic one-swarm swarm layout supplies
    correctly shaped positions without changing the timed work.
    """
    if not settings.torsion_shadowing:
        return None, None
    swarm = Swarm(
        crystal=structure,
        settings=settings,
        n_particles=candidate,
        n_swarms=1,
    )
    external, internal = swarm.get_initial_positions()
    return np.asarray(external), np.asarray(internal)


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
    min_timed_samples: int = DEFAULT_PROBE_MIN_SAMPLES,
    deadline: float | None,
    memory_budget_bytes: int | None,
    intensity_block_sizes: tuple[int, int, int, int] | None = None,
    intensity_fast_trig: bool | None = None,
) -> _CandidateProbeOutcome:
    """Measure one candidate through the real step path with robust median timing."""
    baseline_allocated = _cuda_memory_allocated(device)
    _reset_cuda_peak_memory_stats(device)
    prepared: PreparedRun | None = None
    step_times: list[float] = []
    peak_memory_bytes: int | None = None
    if intensity_block_sizes is None or intensity_fast_trig is None:
        _block_s, default_blocks, default_fast_trig = _resolve_probe_triton_config(
            settings
        )
        if intensity_block_sizes is None:
            intensity_block_sizes = default_blocks
        if intensity_fast_trig is None:
            intensity_fast_trig = default_fast_trig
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
                intensity_block_sizes=intensity_block_sizes,
                intensity_fast_trig=intensity_fast_trig,
            )
            config = resolve_config(structure, settings, overrides)
            initial_external, initial_internal = _probe_initial_positions(
                structure, settings, candidate
            )
            prepared = prepare_run(
                structure,
                config,
                external=initial_external,
                internal=initial_internal,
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
                        )
                    )
                _run_optimisation_step(prepared, config, step_index)
                step_index += 1
            _synchronize_device(device)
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
            if len(step_times) < min_timed_samples:
                sampled = len(step_times)
                reason = (
                    _TIME_BUDGET_FAILURE
                    if deadline is not None and time.monotonic() >= deadline
                    else f"{_LOW_SAMPLE_FAILURE}: {sampled} < {min_timed_samples}"
                )
                return _CandidateProbeOutcome(
                    CandidateMeasurement.failed(
                        candidate,
                        reason,
                        peak_memory_bytes=peak_memory_bytes,
                    )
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
                    )
                )
            median_step_seconds = float(statistics.median(step_times))
            mad_seconds = float(
                statistics.median(
                    [abs(value - median_step_seconds) for value in step_times]
                )
            )
            range_seconds = float(max(step_times) - min(step_times))
            predicted_iteration_seconds = predict_iteration_seconds(
                median_step_seconds,
                int(settings.n_LO_iters),
            )
            throughput = float(candidate) / median_step_seconds
            return _CandidateProbeOutcome(
                CandidateMeasurement(
                    candidate=int(candidate),
                    throughput=throughput,
                    step_time_seconds=median_step_seconds,
                    predicted_iteration_seconds=predicted_iteration_seconds,
                    peak_memory_bytes=peak_memory_bytes,
                    sample_count=len(step_times),
                    step_time_mad_seconds=mad_seconds,
                    step_time_range_seconds=range_seconds,
                    succeeded=True,
                ),
                step_times_seconds=tuple(step_times),
            )
    except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
        peak_memory_bytes = _peak_memory_incremental(device, baseline_allocated)
        return _CandidateProbeOutcome(
            CandidateMeasurement.failed(
                candidate,
                f"out of memory: {exc}",
                peak_memory_bytes=peak_memory_bytes,
            )
        )
    except RuntimeError as exc:
        peak_memory_bytes = _peak_memory_incremental(device, baseline_allocated)
        if is_out_of_memory_error(exc):
            return _CandidateProbeOutcome(
                CandidateMeasurement.failed(
                    candidate,
                    f"out of memory: {exc}",
                    peak_memory_bytes=peak_memory_bytes,
                )
            )
        return _CandidateProbeOutcome(
            CandidateMeasurement.failed(
                candidate,
                f"candidate probe failed: {type(exc).__name__}: {exc}",
                peak_memory_bytes=peak_memory_bytes,
            )
        )
    except Exception as exc:
        peak_memory_bytes = _peak_memory_incremental(device, baseline_allocated)
        return _CandidateProbeOutcome(
            CandidateMeasurement.failed(
                candidate,
                f"candidate probe failed: {type(exc).__name__}: {exc}",
                peak_memory_bytes=peak_memory_bytes,
            )
        )
    finally:
        prepared = None
        _safe_cleanup_device(device)


def _combine_repeat_outcomes(
    candidate: int,
    outcomes: Sequence[_CandidateProbeOutcome],
    settings: Settings,
) -> CandidateMeasurement:
    """Combine repeated measurement passes for one candidate into one measurement."""
    if not outcomes:
        return CandidateMeasurement.failed(candidate, "candidate was not measured")
    successful = [outcome for outcome in outcomes if outcome.measurement.succeeded]
    if not successful:
        return outcomes[0].measurement
    raw_samples = [
        sample
        for outcome in successful
        for sample in outcome.step_times_seconds
        if math.isfinite(sample) and sample > 0.0
    ]
    peak_values = [
        outcome.measurement.peak_memory_bytes
        for outcome in successful
        if outcome.measurement.peak_memory_bytes is not None
    ]
    peak_memory = max(peak_values) if peak_values else None
    if raw_samples:
        median_step = float(statistics.median(raw_samples))
        mad = float(
            statistics.median([abs(value - median_step) for value in raw_samples])
        )
        range_seconds: float | None = float(max(raw_samples) - min(raw_samples))
        sample_count: int | None = len(raw_samples)
    else:
        step_values = [
            value
            for outcome in successful
            if outcome.measurement.step_time_seconds is not None
            and math.isfinite(outcome.measurement.step_time_seconds)
            and outcome.measurement.step_time_seconds > 0.0
            for value in [float(outcome.measurement.step_time_seconds)]
        ]
        if step_values:
            median_step = float(statistics.median(step_values))
        else:
            ordered = sorted(
                successful, key=lambda outcome: outcome.measurement.throughput
            )
            chosen = ordered[len(ordered) // 2].measurement
            if chosen.throughput > 0.0:
                median_step = float(candidate) / chosen.throughput
            elif chosen.step_time_seconds is not None:
                median_step = float(chosen.step_time_seconds)
            else:
                return chosen
        sample_counts = [
            outcome.measurement.sample_count
            for outcome in successful
            if outcome.measurement.sample_count is not None
        ]
        sample_count = sum(sample_counts) if sample_counts else None
        mads = [
            outcome.measurement.step_time_mad_seconds
            for outcome in successful
            if outcome.measurement.step_time_mad_seconds is not None
        ]
        mad = max(mads) if mads else 0.0
        ranges = [
            outcome.measurement.step_time_range_seconds
            for outcome in successful
            if outcome.measurement.step_time_range_seconds is not None
        ]
        range_seconds = max(ranges) if ranges else None
    predicted_iteration_seconds = predict_iteration_seconds(
        median_step,
        int(settings.n_LO_iters),
    )
    return CandidateMeasurement(
        candidate=int(candidate),
        throughput=float(candidate) / median_step,
        step_time_seconds=median_step,
        predicted_iteration_seconds=predicted_iteration_seconds,
        peak_memory_bytes=peak_memory,
        sample_count=sample_count,
        step_time_mad_seconds=mad,
        step_time_range_seconds=range_seconds,
        succeeded=True,
    )


def _probe_candidates(
    candidates: Sequence[int],
    *,
    measure: Callable[[int], _CandidateProbeOutcome],
    deadline: float | None,
    clock: Callable[[], float],
    memory_budget_bytes: int | None,
    plateau_gain_threshold: float,
    plateau_confirmations: int = DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
    min_candidates: int = DEFAULT_PROBE_MIN_CANDIDATES,
    warmup_steps: int = DEFAULT_PROBE_WARMUP_STEPS,
    min_timed_samples: int = DEFAULT_PROBE_MIN_SAMPLES,
) -> tuple[tuple[CandidateMeasurement, ...], ProbeStopReason]:
    """Run candidate measurements with budget, memory, OOM and confirmed-plateau stops.

    Plateau detection compares each successful candidate against the running
    best throughput rather than only the immediately previous candidate. A
    gain strictly above ``plateau_gain_threshold`` of the running best resets
    the confirmation streak; smaller positive gains, equal results and
    regressions count as non-improving confirmations. The sweep stops after
    ``plateau_confirmations`` consecutive confirmations once at least
    ``min_candidates`` successful candidates have been measured. Because every
    strict gain advances the running best, gradual micro-noise at or below the
    threshold cannot keep resetting the streak, while a later occupancy jump
    above the threshold still resets it and is probed. Before each candidate it
    estimates time and memory requirements from the previous successful
    candidate so a budget or memory ceiling stops recursion before an oversized
    allocation occurs.
    """
    measurements: list[CandidateMeasurement] = []
    stop_reason = ProbeStopReason.COMPLETED
    running_best: float | None = None
    non_improving = 0
    successful_count = 0
    last_candidate: int | None = None
    last_step_seconds: float | None = None
    last_peak_memory: int | None = None
    for candidate in candidates:
        now = clock() if deadline is not None else 0.0
        if deadline is not None and now >= deadline:
            stop_reason = ProbeStopReason.TIME_BUDGET
            break
        if (
            deadline is not None
            and last_step_seconds is not None
            and last_candidate is not None
            and last_candidate > 0
        ):
            expected_step = last_step_seconds * (candidate / last_candidate)
            required_seconds = expected_step * (warmup_steps + min_timed_samples)
            if now + required_seconds > deadline:
                stop_reason = ProbeStopReason.TIME_BUDGET
                break
        if (
            memory_budget_bytes is not None
            and last_peak_memory is not None
            and last_candidate is not None
            and last_candidate > 0
            and candidate > last_candidate
        ):
            predicted_peak = int(last_peak_memory * (candidate / last_candidate))
            if predicted_peak > memory_budget_bytes:
                stop_reason = ProbeStopReason.MEMORY_BUDGET
                break
        outcome = measure(candidate)
        measurement = outcome.measurement
        if (
            measurement.succeeded
            and measurement.sample_count is not None
            and measurement.sample_count < min_timed_samples
        ):
            measurement = CandidateMeasurement.failed(
                measurement.candidate,
                (
                    f"{_LOW_SAMPLE_FAILURE}: {measurement.sample_count} "
                    f"< {min_timed_samples}"
                ),
                peak_memory_bytes=measurement.peak_memory_bytes,
            )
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
            previous_best = running_best
            if previous_best is None:
                running_best = throughput
                non_improving = 0
            elif throughput > previous_best:
                running_best = throughput
                # Only a gain above the configured tolerance breaks the
                # confirmation streak; smaller positive gains count as
                # confirmations while still advancing the running best, so
                # monotone micro-noise plateaus and a later real jump resets.
                if throughput > previous_best * (1.0 + plateau_gain_threshold):
                    non_improving = 0
                else:
                    non_improving += 1
            else:
                non_improving += 1
            successful_count += 1
            last_candidate = candidate
            last_step_seconds = measurement.step_time_seconds
            last_peak_memory = measurement.peak_memory_bytes
            if (
                successful_count >= min_candidates
                and non_improving >= plateau_confirmations
            ):
                stop_reason = ProbeStopReason.PLATEAU
                break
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
        if _LOW_SAMPLE_FAILURE in failure_reason:
            stop_reason = ProbeStopReason.INSUFFICIENT_SAMPLES
            break
        stop_reason = ProbeStopReason.CANDIDATE_ERROR
        break
    return tuple(measurements), stop_reason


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
            raw_serialised = zmat.to_json(return_json=False)
            if not isinstance(raw_serialised, dict):
                raise TypeError("fragment JSON payload must be a mapping")
            serialised = dict(raw_serialised)
            serialised.pop("filename", None)
        except Exception:
            serialised = {
                name: getattr(zmat, name)
                for name in (
                    "elements",
                    "elements_no_H",
                    "coords",
                    "coords_no_H",
                    "bond_connection",
                    "angle_connection",
                    "torsion_connection",
                    "bond_refinable",
                    "angle_refinable",
                    "torsion_refinable",
                    "dw_factors",
                    "occus",
                    "atom_names",
                    "atom_names_no_H",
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
    n_reflections: int | None,
    profile: bool,
    step: int,
    probe_seconds: float,
    warmup_steps: int,
    timed_steps: int,
    probe_repeats: int,
    plateau_gain_threshold: float,
    plateau_confirmations: int,
    min_candidates: int,
    min_timed_samples: int,
    candidates: Sequence[int] | None,
) -> dict[str, Any]:
    """Return the performance-relevant settings and probe-policy payload.

    Configured ``n_swarms`` and requested particle totals are intentionally
    excluded: automatic particle resolution must be independent of the hidden
    manual swarm count.
    """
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
        "dw_annealing_enabled": settings.dw_annealing_enabled,
        "dw_annealing_schedule": settings.dw_annealing_schedule,
        "dw_annealing_start_boost": settings.dw_annealing_start_boost,
        "dw_annealing_end_boost": settings.dw_annealing_end_boost,
        "reflection_percentage": settings.reflection_percentage,
        "ignore_H_atoms": settings.ignore_H_atoms,
        "temperature": settings.temperature,
        "particle_count_mode": settings.particle_count_mode,
        "backend": settings.backend,
        "geometry_backend": settings.geometry_backend,
        "intensities_backend": settings.intensities_backend,
        "triton_block_s": settings.triton_block_s,
        "triton_block_mode": settings.triton_block_mode,
        "intensity_triton_blocks": settings.intensity_triton_blocks,
        "allow_compile": settings.allow_compile,
        "compile_mode": settings.compile_mode,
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
        "n_reflections": n_reflections,
        "profile": profile,
        "step": step,
        "warmup_steps": warmup_steps,
        "timed_steps": timed_steps,
        "probe_repeats": probe_repeats,
        "plateau_gain_threshold": plateau_gain_threshold,
        "plateau_confirmations": plateau_confirmations,
        "min_candidates": min_candidates,
        "min_timed_samples": min_timed_samples,
        "selection_algorithm_version": SELECTION_ALGORITHM_VERSION,
        "candidate_generator_version": CANDIDATE_GENERATOR_VERSION,
        "prediction_scope": PROBE_PREDICTION_SCOPE,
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
    probe_seconds: float,
    warmup_steps: int,
    timed_steps: int,
    probe_repeats: int = DEFAULT_PROBE_REPEATS,
    probe_triton_block_s: int | None = None,
    probe_intensity_blocks: tuple[int, int, int, int] | None = None,
    probe_fast_trig: bool | None = None,
    plateau_gain_threshold: float = DEFAULT_PROBE_PLATEAU_GAIN,
    plateau_confirmations: int = DEFAULT_PROBE_PLATEAU_CONFIRMATIONS,
    min_candidates: int = DEFAULT_PROBE_MIN_CANDIDATES,
    min_timed_samples: int = DEFAULT_PROBE_MIN_SAMPLES,
    candidates: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Build the canonical cache-key payload for one particle tuning context.

    Backend metadata is resolved from the requested settings with a clean
    disable state so process-local backend failures cannot make estimate and
    fresh-worker keys differ. The payload excludes configured ``n_swarms`` and
    requested particle totals; it includes structure content, hardware/runtime
    metadata, dtype/device and all backend and CUDA kernel block settings,
    including the actual resolved probe sample block, intensity blocks and
    fast-trig mode so changed kernel defaults invalidate cached timings.
    """
    probe_triton_block_s, probe_intensity_blocks, probe_fast_trig = (
        _probe_triton_config_for(
            settings,
            block_s=probe_triton_block_s,
            blocks=probe_intensity_blocks,
            fast_trig=probe_fast_trig,
        )
    )
    backend_metadata = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=triton_available(),
        has_restraints=_structure_has_restraints(structure, settings),
        disable_state={},
        strict=False,
    )
    settings_payload = _json_normalise(
        _settings_fingerprint_payload(
            settings,
            learning_rate=learning_rate,
            n_reflections=n_reflections,
            profile=profile,
            step=step,
            probe_seconds=probe_seconds,
            warmup_steps=warmup_steps,
            timed_steps=timed_steps,
            probe_repeats=probe_repeats,
            plateau_gain_threshold=plateau_gain_threshold,
            plateau_confirmations=plateau_confirmations,
            min_candidates=min_candidates,
            min_timed_samples=min_timed_samples,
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
            "triton": {
                "triton_block_s": settings.triton_block_s,
                "triton_block_mode": settings.triton_block_mode,
                "intensity_triton_blocks": settings.intensity_triton_blocks,
                "backend": settings.backend,
                "geometry_backend": settings.geometry_backend,
                "intensities_backend": settings.intensities_backend,
                "allow_compile": settings.allow_compile,
                "compile_mode": settings.compile_mode,
            },
            "probe_triton": {
                "triton_block_s": probe_triton_block_s,
                "intensity_blocks": list(probe_intensity_blocks),
                "fast_trig": probe_fast_trig,
            },
            "dtype": str(dtype),
            "device": str(device),
            "structure_fingerprint": _structure_fingerprint(structure),
            "settings_fingerprint": payload_fingerprint(settings_payload),
            "swarm_size": int(settings.swarm_size),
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
        "sample_count": measurement.sample_count,
        "step_time_mad_seconds": measurement.step_time_mad_seconds,
        "step_time_range_seconds": measurement.step_time_range_seconds,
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
        sample_count = payload.get("sample_count")
        mad = payload.get("step_time_mad_seconds")
        time_range = payload.get("step_time_range_seconds")
        failure_reason = payload.get("failure_reason")
        for value in (step_time, predicted, mad, time_range):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                return None
        if peak_memory is not None and (
            isinstance(peak_memory, bool) or not isinstance(peak_memory, int)
        ):
            return None
        if sample_count is not None and (
            isinstance(sample_count, bool)
            or not isinstance(sample_count, int)
            or sample_count <= 0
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
            sample_count=sample_count,
            step_time_mad_seconds=None if mad is None else float(mad),
            step_time_range_seconds=None if time_range is None else float(time_range),
            succeeded=succeeded,
            failure_reason=failure_reason,
        )
    except (KeyError, TypeError, ValueError):
        return None


def _result_to_cache_payload(
    result: ParticleTuningResult,
    *,
    swarm_size: int,
) -> dict[str, Any]:
    """Serialise one resolved tuning result into a compact cache payload."""
    return {
        "layer": _CACHE_LAYER,
        "payload_version": _CACHE_PAYLOAD_VERSION,
        "schema_version": TUNING_CACHE_SCHEMA_VERSION,
        "swarm_size": swarm_size,
        "selected_particles": int(result.selected_particles),
        "selected_candidate": (
            None
            if result.selected_measurement is None
            else int(result.selected_measurement.candidate)
        ),
        "selected_n_swarms": result.n_swarms,
        "measurements": [
            _measurement_to_payload(measurement) for measurement in result.measurements
        ],
        "stop_reason": result.stop_reason,
        "probe_elapsed_seconds": result.probe_elapsed_seconds,
        "probe_triton_block_s": result.probe_triton_block_s,
        "probe_intensity_blocks": (
            None
            if result.probe_intensity_blocks is None
            else list(result.probe_intensity_blocks)
        ),
        "probe_fast_trig": result.probe_fast_trig,
    }


def _result_from_cache_entry(
    entry: TuningCacheEntry,
    *,
    cache_key: str,
    requested_mode: str,
    swarm_size: int,
) -> ParticleTuningResult | None:
    """Parse a cache entry into a result with cache provenance, or None on corruption.

    Selection is re-derived from the stored measurements with the current
    selection algorithm and must match the stored selected candidate. Stale,
    inconsistent or truncated (time-budget, insufficient-sample, candidate-error,
    memory-budget or out-of-memory) entries are treated as cache misses.
    """
    payload = entry.payload
    if payload.get("layer") != _CACHE_LAYER:
        return None
    if payload.get("payload_version") != _CACHE_PAYLOAD_VERSION:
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
    if isinstance(selected_candidate, bool) or not isinstance(selected_candidate, int):
        return None
    derived = select_best_candidate(measurements)
    if derived is None or derived.candidate != selected_candidate:
        return None
    if selected_candidate % swarm_size != 0:
        return None
    selected_n_swarms = payload.get("selected_n_swarms")
    selected_particles = payload.get("selected_particles")
    if (
        isinstance(selected_n_swarms, bool)
        or not isinstance(selected_n_swarms, int)
        or isinstance(selected_particles, bool)
        or not isinstance(selected_particles, int)
    ):
        return None
    if selected_particles != selected_candidate:
        return None
    if selected_n_swarms * swarm_size != selected_particles:
        return None
    stop_reason = payload.get("stop_reason")
    if not isinstance(stop_reason, str) or not _is_cacheable_stop_reason(stop_reason):
        return None
    probe_elapsed = payload.get("probe_elapsed_seconds")
    if probe_elapsed is not None and (
        isinstance(probe_elapsed, bool) or not isinstance(probe_elapsed, (int, float))
    ):
        return None
    probe_block = payload.get("probe_triton_block_s")
    if probe_block is not None and (
        isinstance(probe_block, bool)
        or not isinstance(probe_block, int)
        or probe_block <= 0
    ):
        return None
    probe_blocks = payload.get("probe_intensity_blocks")
    parsed_blocks: tuple[int, int, int, int] | None = None
    if probe_blocks is not None:
        if not isinstance(probe_blocks, list) or len(probe_blocks) != 4:
            return None
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in probe_blocks
        ):
            return None
        parsed_blocks = (
            probe_blocks[0],
            probe_blocks[1],
            probe_blocks[2],
            probe_blocks[3],
        )
    probe_fast_trig = payload.get("probe_fast_trig")
    if probe_fast_trig is not None and not isinstance(probe_fast_trig, bool):
        return None
    cache_age_seconds = max(0.0, time.time() - entry.created_at)
    try:
        return ParticleTuningResult(
            selected_particles=selected_candidate,
            provenance=TuningProvenance(
                source=TuningSource.CACHE,
                cache_key=cache_key,
                cache_age_seconds=cache_age_seconds,
                requested_mode=requested_mode,
            ),
            selected_measurement=derived,
            measurements=tuple(measurements),
            predicted_iteration_seconds=derived.predicted_iteration_seconds,
            predicted_throughput=derived.throughput,
            peak_memory_bytes=derived.peak_memory_bytes,
            n_swarms=selected_n_swarms,
            selected_swarm_size=swarm_size,
            stop_reason=stop_reason,
            probe_elapsed_seconds=(
                None if probe_elapsed is None else float(probe_elapsed)
            ),
            probe_triton_block_s=probe_block,
            probe_intensity_blocks=parsed_blocks,
            probe_fast_trig=probe_fast_trig,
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
    "CANDIDATE_GENERATOR_VERSION",
    "DEFAULT_PROBE_MAX_CANDIDATES",
    "DEFAULT_PROBE_MIN_CANDIDATES",
    "DEFAULT_PROBE_MIN_SAMPLES",
    "DEFAULT_PROBE_PLATEAU_CONFIRMATIONS",
    "DEFAULT_PROBE_PLATEAU_GAIN",
    "DEFAULT_PROBE_TIMED_STEPS",
    "DEFAULT_PROBE_WARMUP_STEPS",
    "PARTICLE_CACHE_PAYLOAD_VERSION",
    "PROBE_PREDICTION_SCOPE",
    "ParticleProbeResult",
    "ParticleTuningValidationError",
    "ProbeStopReason",
    "generate_particle_candidates",
    "probe_particle_throughput",
    "tune_particle_count",
    "validate_particle_tuning_context",
]
