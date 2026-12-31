"""Run-preparation tuning resolution for particle counts and Triton block sizes.

Automatic particle-count and Triton block-size modes are resolved once during
run preparation, using the prepared structure, resolved device and the actual
first-iteration tensors and restraints. Manual and default modes perform no
probe or cache work and leave execution settings unchanged. The public
:class:`RunTuningResolution` records typed tuning results plus a strict-JSON
summary suitable for run metadata, manifests and UI preflight snapshots.
"""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from gallop.api.metadata import resolved_backend_metadata
from gallop.api.particle_tuning import (
    PROBE_PREDICTION_SCOPE,
    _bounded_fallback_population,
    tune_particle_count,
)
from gallop.api.runner_models import Reporter
from gallop.core.backends import (
    Backend,
    parse_backend,
    run_cache_scope,
    triton_available,
)
from gallop.core.backends import state as backend_state
from gallop.core.backends.triton_tuning import (
    DEFAULT_SAMPLE_BLOCK_S,
    GEOMETRY_FAMILY,
    INTENSITY_BLOCK_SIZE_NAMES,
    RESTRAINTS_FAMILY,
    SAMPLE_BLOCK_FAMILY,
    TritonBlockSelection,
    TritonProbePolicy,
    intensity_family_name,
    resolve_triton_blocks,
)
from gallop.core.crystal import Crystal
from gallop.core.device import resolve_device
from gallop.optim.local.config import MinimiseOverrides, resolve_config
from gallop.optim.local.preparation import iteration_geometry_inputs, prepare_run
from gallop.optim.settings import Settings
from gallop.optim.swarm import Swarm
from gallop.tuning import (
    CandidateMeasurement,
    ParticleTuningResult,
    TritonBlockTuningResult,
    TuningProvenance,
    TuningSource,
)

if TYPE_CHECKING:
    from gallop.config.request import RunRequest

logger = logging.getLogger(__name__)

_DOCUMENTED_INTENSITY_BLOCKS: tuple[int, int, int, int] = (128, 16, 128, 8)


@dataclass(frozen=True, slots=True)
class RunTuningResolution:
    """Resolved particle and Triton tuning values with provenance for one run.

    Attributes:
        particle_mode: Requested particle-count mode.
        triton_block_mode: Requested sample-block mode.
        intensity_triton_blocks: Requested intensity-block mode.
        resolved_n_swarms: Effective number of PSO swarms for execution.
        resolved_swarm_size: Effective fixed particles per swarm for execution.
        particle_source: How the effective particle population was resolved.
        particle_result: Typed particle tuning result, including measurements.
        triton_selection: Concrete Triton block selection and per-family results.
        tuning_performed: Whether any automatic mode required resolution work.
        use_resolved_intensity_options: Whether resolved intensity options must
            be forwarded explicitly to minimisation and dispatch.
        cache_dir: Caller-supplied tuning cache directory, when present.
        warnings: Concise fallback warnings emitted during resolution.
        particle_probe_seconds: Configured time budget for the particle probe.
        triton_probe_policy: Per-family CUDA kernel block probe budget policy.
    """

    particle_mode: str
    triton_block_mode: str
    intensity_triton_blocks: str
    resolved_n_swarms: int
    resolved_swarm_size: int
    particle_source: TuningSource
    particle_result: ParticleTuningResult
    triton_selection: TritonBlockSelection
    tuning_performed: bool
    use_resolved_intensity_options: bool
    cache_dir: Path | str | None = None
    warnings: tuple[str, ...] = ()
    particle_probe_seconds: float | None = None
    triton_probe_policy: TritonProbePolicy = field(default_factory=TritonProbePolicy)

    @property
    def resolved_particles(self) -> int:
        """Return the effective total particle count for execution."""
        return self.resolved_n_swarms * self.resolved_swarm_size

    def apply_to_settings(self, settings: Settings) -> Settings:
        """Return execution settings with resolved concrete values applied.

        Automatic population resolution selects ``n_swarms`` while keeping
        ``swarm_size`` fixed. Probe and cache selections are always applied;
        fallbacks are applied only when a positive particle cap clamped the
        fallback population away from the configured counts, so uncapped
        fallbacks keep the original settings object. Resolved sample blocks are
        applied only in automatic sample-block mode, and manual/default modes
        return the original settings object unchanged.
        """
        apply_particle = self.particle_source in (
            TuningSource.PROBE,
            TuningSource.CACHE,
        ) or (
            self.resolved_n_swarms,
            self.resolved_swarm_size,
        ) != (int(settings.n_swarms), int(settings.swarm_size))
        apply_sample_block = self.triton_block_mode == "auto"
        resolved_block = self.triton_selection.triton_block_s
        if apply_particle and apply_sample_block:
            return replace(
                settings,
                n_swarms=self.resolved_n_swarms,
                swarm_size=self.resolved_swarm_size,
                triton_block_s=resolved_block,
            )
        if apply_particle:
            return replace(
                settings,
                n_swarms=self.resolved_n_swarms,
                swarm_size=self.resolved_swarm_size,
            )
        if apply_sample_block:
            return replace(settings, triton_block_s=resolved_block)
        return settings

    def to_dict(self) -> dict[str, Any]:
        """Return a compact strict-JSON tuning summary for metadata and snapshots."""
        particle = self.particle_result
        selection = self.triton_selection
        probe_triton = _probe_triton_summary(particle)
        run_triton = {
            "triton_block_s": selection.triton_block_s,
            "intensity_blocks": list(selection.intensity_blocks),
            "fast_trig": selection.fast_trig,
        }
        particle_summary: dict[str, Any] = {
            "requested_mode": self.particle_mode,
            "source": particle.provenance.source.value,
            "n_swarms": self.resolved_n_swarms,
            "swarm_size": self.resolved_swarm_size,
            "total_particles": self.resolved_particles,
            "cache_key": particle.provenance.cache_key,
            "cache_age_seconds": _finite_or_none(particle.provenance.cache_age_seconds),
            "fallback_reason": particle.provenance.fallback_reason,
            "predicted_iteration_seconds": _finite_or_none(
                particle.predicted_iteration_seconds
            ),
            "predicted_iteration_scope": PROBE_PREDICTION_SCOPE,
            "predicted_throughput": _finite_or_none(particle.predicted_throughput),
            "peak_memory_bytes": particle.peak_memory_bytes,
            "stop_reason": particle.stop_reason,
            "probe_elapsed_seconds": _finite_or_none(particle.probe_elapsed_seconds),
            "probe_triton": probe_triton,
            "run_triton": run_triton,
            "triton_config_matches_run": _triton_config_matches(
                probe_triton, run_triton
            ),
            "selected_measurement": _measurement_to_dict(particle.selected_measurement),
            "measurements": _measurements_summary(particle.measurements),
        }
        family_summaries = {
            family: _triton_result_to_dict(result)
            for family, result in selection.results.items()
        }
        triton_summary: dict[str, Any] = {
            "requested_modes": {
                "triton_block_mode": self.triton_block_mode,
                "intensity_triton_blocks": self.intensity_triton_blocks,
            },
            "triton_block_s": selection.triton_block_s,
            "intensity_blocks": list(selection.intensity_blocks),
            "fast_trig": selection.fast_trig,
            "families": family_summaries,
        }
        policy = self.triton_probe_policy
        probe_budgets = {
            "particle_probe_seconds": _finite_or_none(self.particle_probe_seconds),
            "cuda_kernel_candidate_timeout_seconds": _finite_or_none(
                policy.candidate_timeout_seconds
            ),
            "cuda_kernel_family_probe_time_budget_seconds": _finite_or_none(
                policy.probe_time_budget_seconds
            ),
            "cuda_kernel_probe_warmup": policy.warmup,
            "cuda_kernel_probe_repeats": policy.repeats,
        }
        return {
            "requested_modes": {
                "particle_count_mode": self.particle_mode,
                "triton_block_mode": self.triton_block_mode,
                "intensity_triton_blocks": self.intensity_triton_blocks,
            },
            "cache_dir_present": self.cache_dir is not None,
            "cache_dir": None if self.cache_dir is None else str(self.cache_dir),
            "tuning_performed": self.tuning_performed,
            "particle": particle_summary,
            "triton": triton_summary,
            "probe_budgets": probe_budgets,
            "warnings": list(self.warnings),
        }


def resolve_run_tuning(
    structure: Crystal,
    settings: Settings,
    *,
    device: torch.device | str | None = None,
    use_multi_gpu: bool = False,
    n_reflections: int | None = None,
    profile: bool = False,
    step: int = 1,
    dtype: torch.dtype = torch.float32,
    learning_rate: float | None = None,
    mdb_file: str | None = None,
    cache_dir: Path | str | None = None,
    force_refresh: bool = False,
    reporter: Reporter | None = None,
) -> RunTuningResolution:
    """Resolve automatic particle and Triton tuning once for a prepared run.

    Manual particle and manual/default Triton modes perform no probe, tuner or
    cache work. Automatic particle tuning validates a single CUDA context and
    applies the selected population before Triton inputs are prepared.
    Automatic Triton tuning resolves block sizes from the actual first-iteration
    tensors; multi-GPU, CPU, reference and non-Triton runs return tested defaults
    with fallback provenance without probing.

    Args:
        structure: Prepared GALLOP structure with data, Z-matrices and
            restraints already attached.
        settings: Frozen runtime settings with the requested tuning modes.
        device: Optional resolved execution device override.
        use_multi_gpu: Whether execution splits particles across CUDA devices.
        n_reflections: Reflection subset size used by the run.
        profile: Whether profile chi-squared is enabled.
        step: Profile sampling step.
        dtype: Floating-point dtype for the run.
        learning_rate: Optional learning rate; defaults to ``settings.lr``.
        mdb_file: Optional DASH Mogul distribution-bias file for initial
            position sampling.
        cache_dir: Optional caller-supplied tuning cache directory.
        force_refresh: Ignore cached tuning entries and recompute.
        reporter: Optional reporter receiving phase and warning callbacks.

    Returns:
        :class:`RunTuningResolution` with concrete values, typed tuning results
        and a strict-JSON metadata summary.
    """
    resolved_device = _resolve_tuning_device(settings, device)
    particle_mode = str(settings.particle_count_mode)
    triton_mode = str(settings.triton_block_mode)
    intensity_mode = str(settings.intensity_triton_blocks)
    particle_auto = particle_mode == "auto_throughput"
    triton_auto = triton_mode == "auto" or intensity_mode == "auto"
    tuning_performed = particle_auto or triton_auto
    configured_n_swarms = int(settings.n_swarms)
    configured_swarm_size = int(settings.swarm_size)
    warnings: list[str] = []
    if tuning_performed:
        _report_phase(reporter, "tuning")

    def run_particle_resolution(
        *,
        probe_block_s: int | None = None,
        probe_blocks: tuple[int, int, int, int] | None = None,
        probe_fast_trig: bool | None = None,
    ) -> ParticleTuningResult:
        """Resolve the particle population, optionally with explicit probe kernel blocks."""
        try:
            with _preserve_rng_state():
                return tune_particle_count(
                    structure,
                    settings,
                    cache_dir=cache_dir,
                    requested_n_swarms=configured_n_swarms,
                    device=resolved_device,
                    dtype=dtype,
                    n_reflections=n_reflections,
                    profile=profile,
                    step=step,
                    learning_rate=learning_rate,
                    force_refresh=force_refresh,
                    probe_triton_block_s=probe_block_s,
                    probe_intensity_blocks=probe_blocks,
                    probe_fast_trig=probe_fast_trig,
                )
        except Exception as exc:
            reason = f"particle throughput probe failed ({type(exc).__name__}: {exc})"
            return _fallback_particle_result(
                configured_n_swarms,
                configured_swarm_size,
                requested_mode=particle_mode,
                fallback_reason=reason,
                max_particles=_positive_particle_cap(settings),
            )

    def summarize_particle_result(
        result: ParticleTuningResult,
    ) -> tuple[int, int, TuningSource]:
        """Derive effective population/source and record fallback warnings once."""
        n_swarms, swarm_size = _resolved_swarm_population(
            result,
            fallback_swarm_size=configured_swarm_size,
        )
        source = result.provenance.source
        if source is TuningSource.FALLBACK:
            reason = (
                result.provenance.fallback_reason
                or "particle throughput probe unavailable"
            )
            configured_total = configured_n_swarms * configured_swarm_size
            if n_swarms * swarm_size < configured_total:
                message = (
                    "Particle-count auto-tuning fell back to a cap-bounded population "
                    f"({n_swarms} swarms x {swarm_size} particles per swarm): {reason}"
                )
            else:
                message = (
                    "Particle-count auto-tuning fell back to the configured population "
                    f"({n_swarms} swarms x {swarm_size} particles per swarm): {reason}"
                )
            if message not in warnings:
                warnings.append(message)
                _warn(reporter, message)
        return n_swarms, swarm_size, source

    if particle_auto:
        particle_result = run_particle_resolution()
        resolved_n_swarms, resolved_swarm_size, particle_source = (
            summarize_particle_result(particle_result)
        )
    else:
        resolved_n_swarms = configured_n_swarms
        resolved_swarm_size = configured_swarm_size
        particle_source = TuningSource.MANUAL
        particle_result = ParticleTuningResult(
            selected_particles=configured_n_swarms * configured_swarm_size,
            provenance=TuningProvenance(
                source=TuningSource.MANUAL,
                requested_mode=particle_mode,
            ),
            n_swarms=configured_n_swarms,
            selected_swarm_size=configured_swarm_size,
        )

    if particle_source in (TuningSource.PROBE, TuningSource.CACHE) or (
        resolved_n_swarms,
        resolved_swarm_size,
    ) != (configured_n_swarms, configured_swarm_size):
        execution_settings = replace(
            settings,
            n_swarms=resolved_n_swarms,
            swarm_size=resolved_swarm_size,
        )
    else:
        execution_settings = settings

    fast_trig_default, default_blocks = _default_intensity_settings()
    if triton_auto:
        geometry_backend, intensity_backend = _resolved_backend_names(
            structure, execution_settings, resolved_device
        )
        unavailable_reason = _triton_probe_unavailable_reason(
            settings=execution_settings,
            device=resolved_device,
            use_multi_gpu=use_multi_gpu,
            geometry_backend=geometry_backend,
            intensity_backend=intensity_backend,
            has_restraints=_has_restraints(structure, execution_settings),
        )
        if unavailable_reason is None:
            try:
                with _preserve_rng_state():
                    with run_cache_scope():
                        selection = _resolve_triton_selection_for_run(
                            structure,
                            execution_settings,
                            device=resolved_device,
                            n_reflections=n_reflections,
                            profile=profile,
                            step=step,
                            dtype=dtype,
                            learning_rate=learning_rate,
                            mdb_file=mdb_file,
                            fast_trig=fast_trig_default,
                            cache_dir=cache_dir,
                            force_refresh=force_refresh,
                        )
            except Exception as exc:
                reason = (
                    f"CUDA kernel block auto-tuning failed "
                    f"({type(exc).__name__}: {exc}); using tested defaults"
                )
                selection = _synthetic_triton_selection(
                    execution_settings,
                    fast_trig=fast_trig_default,
                    default_blocks=default_blocks,
                    fallback_reason=reason,
                )
        else:
            selection = _synthetic_triton_selection(
                execution_settings,
                fast_trig=fast_trig_default,
                default_blocks=default_blocks,
                fallback_reason=unavailable_reason,
            )
        for message in _triton_fallback_messages(selection):
            warnings.append(message)
            _warn(reporter, message)
    else:
        selection = _synthetic_triton_selection(
            execution_settings,
            fast_trig=fast_trig_default,
            default_blocks=default_blocks,
            fallback_reason=None,
        )

    if (
        particle_auto
        and triton_auto
        and particle_source in (TuningSource.PROBE, TuningSource.CACHE)
        and particle_result.probe_triton_block_s is not None
    ):
        probe_config = (
            particle_result.probe_triton_block_s,
            particle_result.probe_intensity_blocks,
            particle_result.probe_fast_trig,
        )
        run_config = (
            int(selection.triton_block_s),
            tuple(int(value) for value in selection.intensity_blocks),
            bool(selection.fast_trig),
        )
        if probe_config != run_config:
            particle_result = run_particle_resolution(
                probe_block_s=run_config[0],
                probe_blocks=(
                    run_config[1][0],
                    run_config[1][1],
                    run_config[1][2],
                    run_config[1][3],
                ),
                probe_fast_trig=run_config[2],
            )
            resolved_n_swarms, resolved_swarm_size, particle_source = (
                summarize_particle_result(particle_result)
            )

    return RunTuningResolution(
        particle_mode=particle_mode,
        triton_block_mode=triton_mode,
        intensity_triton_blocks=intensity_mode,
        resolved_n_swarms=resolved_n_swarms,
        resolved_swarm_size=resolved_swarm_size,
        particle_source=particle_source,
        particle_result=particle_result,
        triton_selection=selection,
        tuning_performed=tuning_performed,
        use_resolved_intensity_options=intensity_mode == "auto",
        cache_dir=cache_dir,
        warnings=tuple(warnings),
        particle_probe_seconds=float(settings.auto_probe_seconds),
        triton_probe_policy=TritonProbePolicy(),
    )


def prepare_tuning_for_request(
    request: RunRequest,
    *,
    tuning_cache_dir: Path | str | None = None,
    force_refresh: bool = False,
    reporter: Reporter | None = None,
) -> RunTuningResolution:
    """Prepare tuning from a validated run request without running optimisation.

    This helper builds the same structure, resolved device and settings that
    Runner uses and resolves the tuning modes once. UI preflight validation can
    call it directly to obtain concrete values and JSON provenance before
    creating a run snapshot.

    Args:
        request: Validated programmatic run request.
        tuning_cache_dir: Optional caller-supplied tuning cache directory.
        force_refresh: Ignore cached tuning entries and recompute.
        reporter: Optional reporter receiving phase and warning callbacks.

    Returns:
        :class:`RunTuningResolution` for the requested run context.
    """
    from gallop.api.runner import Runner

    runner = Runner(
        request,
        reporter=reporter,
        tuning_cache_dir=tuning_cache_dir,
    )
    return runner.prepare_tuning(force_refresh=force_refresh)


def _positive_particle_cap(settings: Settings) -> int | None:
    """Return the positive automatic particle cap, or None when unlimited."""
    value = int(settings.auto_max_particles)
    return value if value > 0 else None


def _fallback_particle_result(
    configured_n_swarms: int,
    configured_swarm_size: int,
    *,
    requested_mode: str,
    fallback_reason: str,
    max_particles: int | None = None,
) -> ParticleTuningResult:
    """Build a clean capped fallback result for an automatic particle failure."""
    bounded_n_swarms, cap_reason = _bounded_fallback_population(
        configured_n_swarms,
        configured_swarm_size,
        max_particles,
    )
    effective_reason = (
        f"{fallback_reason}; {cap_reason}"
        if cap_reason is not None and fallback_reason
        else (cap_reason or fallback_reason)
    )
    return ParticleTuningResult(
        selected_particles=bounded_n_swarms * configured_swarm_size,
        provenance=TuningProvenance(
            source=TuningSource.FALLBACK,
            fallback_reason=effective_reason,
            requested_mode=requested_mode,
        ),
        n_swarms=bounded_n_swarms,
        selected_swarm_size=configured_swarm_size,
    )


def _resolved_swarm_population(
    particle_result: ParticleTuningResult,
    *,
    fallback_swarm_size: int,
) -> tuple[int, int]:
    """Return consistent resolved (n_swarms, fixed swarm_size) from a tuning result."""
    selected_particles = int(particle_result.selected_particles)
    selected_swarm_size = particle_result.selected_swarm_size
    swarm_size = (
        fallback_swarm_size if selected_swarm_size is None else int(selected_swarm_size)
    )
    if swarm_size <= 0 or selected_particles % swarm_size != 0:
        raise ValueError(
            "particle tuning result selected_particles must be a positive multiple "
            "of swarm_size"
        )
    derived_swarms = selected_particles // swarm_size
    if (
        particle_result.n_swarms is not None
        and int(particle_result.n_swarms) != derived_swarms
    ):
        raise ValueError(
            "particle tuning result n_swarms is inconsistent with selected_particles "
            "and selected_swarm_size"
        )
    return derived_swarms, swarm_size


def _resolve_tuning_device(
    settings: Settings, device: torch.device | str | None
) -> torch.device:
    """Resolve an explicit device override or the configured run device."""
    if device is not None:
        return resolve_device(device)
    if settings.device == "multi":
        if (
            settings.particle_division
            and torch.cuda.is_available()
            and torch.cuda.device_count() > 0
        ):
            return resolve_device(f"cuda:{int(settings.particle_division[0][0])}")
        return resolve_device("cpu")
    return resolve_device(settings.device)


def _has_restraints(structure: Crystal, settings: Settings) -> bool:
    """Return whether settings or the structure declare any restraints."""
    return bool(
        settings.restraints
        or structure.distance_restraints
        or structure.angle_restraints
        or structure.torsion_restraints
    )


def _resolved_backend_names(
    structure: Crystal,
    settings: Settings,
    device: torch.device,
) -> tuple[str, str]:
    """Resolve geometry and intensity backend tier names for the run context."""
    metadata = resolved_backend_metadata(
        settings,
        is_cuda=device.type == "cuda",
        triton_available=triton_available(),
        has_restraints=_has_restraints(structure, settings),
        strict=False,
    )
    return str(metadata["geometry_backend"]), str(metadata["intensities_backend"])


def resolved_restraint_backend_name(
    *,
    restraint_request: Backend | str,
    is_cuda: bool,
    cuda_kernel_support: bool,
    has_restraints: bool,
) -> str:
    """Return the restraint kernel tier name used by CUDA kernel probe gating.

    Restraint backends follow the global ``backend`` setting rather than the
    per-domain geometry/intensity overrides. Explicit ``compile`` is not
    supported for restraint penalties and is treated as a non-fused tier here.
    """
    if not has_restraints:
        return Backend.REFERENCE.value
    explicit = parse_backend(restraint_request)
    if explicit is Backend.REFERENCE or explicit is Backend.COMPILE:
        return Backend.REFERENCE.value
    fused_active = is_cuda and cuda_kernel_support
    return Backend.FUSED.value if fused_active else Backend.REFERENCE.value


def triton_probe_unavailable_reason(
    *,
    is_multi_gpu: bool,
    is_cuda: bool,
    device_label: str,
    cuda_kernel_support: bool,
    geometry_backend: str | None,
    intensity_backend: str | None,
    restraint_backend: str | None = None,
    has_restraints: bool = False,
) -> str | None:
    """Return why automatic CUDA kernel block probing must fall back, or None to probe.

    This shared predicate is used by both preflight validation and run
    preparation so the UI warning and the actual probe gate cannot disagree for
    the same device, backend, per-domain override and restraint-tier
    combination. Geometry, intensity and active restraint kernels each count
    as a probe-eligible fused tier.
    """
    if is_multi_gpu:
        return "multi-GPU runs are not supported for automatic CUDA kernel block tuning"
    if not is_cuda:
        return (
            "automatic CUDA kernel block tuning requires a CUDA device "
            f"(resolved {device_label})"
        )
    if not cuda_kernel_support:
        return (
            "automatic CUDA kernel block tuning requires fused CUDA kernel "
            "support on this host"
        )
    restraint_fused = bool(has_restraints and restraint_backend == Backend.FUSED.value)
    if (
        geometry_backend == Backend.FUSED.value
        or intensity_backend == Backend.FUSED.value
        or restraint_fused
    ):
        return None
    return (
        "the fused CUDA kernel backend is not active for geometry, intensity "
        "or active restraint kernels"
    )


def _triton_probe_unavailable_reason(
    *,
    settings: Settings,
    device: torch.device,
    use_multi_gpu: bool,
    geometry_backend: str,
    intensity_backend: str,
    has_restraints: bool,
) -> str | None:
    """Return why automatic CUDA kernel block probing must fall back, or None to probe."""
    cuda_kernel_support = triton_available()
    restraint_backend = resolved_restraint_backend_name(
        restraint_request=settings.backend,
        is_cuda=device.type == "cuda",
        cuda_kernel_support=cuda_kernel_support,
        has_restraints=has_restraints,
    )
    reason = triton_probe_unavailable_reason(
        is_multi_gpu=use_multi_gpu or settings.device == "multi",
        is_cuda=device.type == "cuda",
        device_label=str(device),
        cuda_kernel_support=cuda_kernel_support,
        geometry_backend=geometry_backend,
        intensity_backend=intensity_backend,
        restraint_backend=restraint_backend,
        has_restraints=has_restraints,
    )
    return None if reason is None else f"{reason}; using tested defaults"


def _default_intensity_settings() -> tuple[bool, tuple[int, int, int, int]]:
    """Return the process-default intensity trig mode and validated block tuple."""
    try:
        module = backend_state.load_backend_module("intensities_triton")
        options = module.resolve_intensity_kernel_options()
        blocks = tuple(int(value) for value in options.blocks)
        if len(blocks) == 4:
            return bool(options.fast_trig), (blocks[0], blocks[1], blocks[2], blocks[3])
    except Exception:
        logger.debug(
            "using documented intensity block defaults because the fused "
            "intensity module could not be queried",
            exc_info=True,
        )
    return True, _DOCUMENTED_INTENSITY_BLOCKS


def _synthetic_triton_selection(
    settings: Settings,
    *,
    fast_trig: bool,
    default_blocks: tuple[int, int, int, int],
    fallback_reason: str | None,
) -> TritonBlockSelection:
    """Build a manual, default or fallback selection without probing or caching."""
    sample_auto = settings.triton_block_mode == "auto"
    intensity_auto = settings.intensity_triton_blocks == "auto"
    sample_block = (
        DEFAULT_SAMPLE_BLOCK_S if sample_auto else int(settings.triton_block_s)
    )
    default_sample = {"triton_block_s": DEFAULT_SAMPLE_BLOCK_S}
    manual_sample = {"triton_block_s": int(settings.triton_block_s)}
    if sample_auto:
        sample_reason = (
            fallback_reason
            or "automatic CUDA kernel block tuning unavailable; using tested defaults"
        )
        sample_result = TritonBlockTuningResult(
            block_sizes=default_sample,
            provenance=TuningProvenance(
                source=TuningSource.FALLBACK,
                fallback_reason=sample_reason,
                requested_mode="auto",
            ),
            kernel=SAMPLE_BLOCK_FAMILY,
        )
    else:
        sample_reason = None
        sample_result = TritonBlockTuningResult(
            block_sizes=manual_sample,
            provenance=TuningProvenance(
                source=TuningSource.MANUAL,
                requested_mode="manual",
            ),
            kernel=SAMPLE_BLOCK_FAMILY,
        )
    results: dict[str, TritonBlockTuningResult] = {SAMPLE_BLOCK_FAMILY: sample_result}
    if sample_auto:
        for family in (GEOMETRY_FAMILY, RESTRAINTS_FAMILY):
            results[family] = TritonBlockTuningResult(
                block_sizes=dict(default_sample),
                provenance=TuningProvenance(
                    source=TuningSource.FALLBACK,
                    fallback_reason=sample_reason,
                    requested_mode="auto",
                ),
                kernel=family,
            )
    intensity_family = intensity_family_name(fast_trig)
    intensity_blocks = dict(
        zip(INTENSITY_BLOCK_SIZE_NAMES, default_blocks, strict=True)
    )
    if intensity_auto:
        intensity_reason = (
            fallback_reason
            or "automatic CUDA kernel block tuning unavailable; using tested defaults"
        )
        intensity_result = TritonBlockTuningResult(
            block_sizes=intensity_blocks,
            provenance=TuningProvenance(
                source=TuningSource.FALLBACK,
                fallback_reason=intensity_reason,
                requested_mode="auto",
            ),
            kernel=intensity_family,
        )
    else:
        intensity_result = TritonBlockTuningResult(
            block_sizes=intensity_blocks,
            provenance=TuningProvenance(
                source=TuningSource.DEFAULT,
                requested_mode="default",
            ),
            kernel=intensity_family,
        )
    results[intensity_family] = intensity_result
    return TritonBlockSelection(
        triton_block_s=sample_block,
        intensity_blocks=default_blocks,
        fast_trig=fast_trig,
        triton_block_mode=str(settings.triton_block_mode),
        intensity_triton_blocks=str(settings.intensity_triton_blocks),
        results=results,
        sample_block_result=sample_result,
        intensity_result=intensity_result,
    )


def _resolve_triton_selection_for_run(
    structure: Crystal,
    settings: Settings,
    *,
    device: torch.device,
    n_reflections: int | None,
    profile: bool,
    step: int,
    dtype: torch.dtype,
    learning_rate: float | None,
    mdb_file: str | None,
    fast_trig: bool,
    cache_dir: Path | str | None,
    force_refresh: bool,
) -> TritonBlockSelection:
    """Resolve Triton blocks using first-iteration inputs for the run population."""
    overrides = MinimiseOverrides(
        n_iterations=int(settings.n_LO_iters),
        n_cooldown=int(settings.n_cooldown),
        device=device,
        dtype=dtype,
        n_reflections=n_reflections,
        learning_rate_schedule=settings.learning_rate_schedule,
        b_bounds_1_cycle=None,
        check_min=1,
        optimizer=settings.optim,
        verbose=False,
        print_every=10,
        learning_rate=learning_rate,
        betas=None,
        eps=1e-8,
        loss=settings.loss,
        start_time=None,
        run=0,
        torsion_shadowing=settings.torsion_shadowing,
        Z_prime=settings.Z_prime,
        mapping=False,
        save_trajectories=False,
        save_grad=False,
        save_loss=False,
        include_dw_factors=settings.include_dw_factors,
        dw_annealing_boost=None,
        dw_annealing_final_boost=None,
        chisqd_solved=None,
        use_progress_bar=False,
        save_cif=False,
        progress_callback=None,
        use_restraints=None,
        restraint_weight_type=settings.restraint_weight_type,
        include_PO=settings.include_PO,
        po_axis=settings.PO_axis,
        notebook=False,
        profile=profile,
        step=step,
    )
    config = resolve_config(structure, settings, overrides)
    swarm = Swarm(crystal=structure, settings=settings)
    external, internal = swarm.get_initial_positions(mdb=mdb_file)
    external_array = np.asarray(external)
    internal_array = np.asarray(internal)
    prepared = prepare_run(
        structure,
        config,
        external=external_array,
        internal=internal_array,
        n_samples=int(external_array.shape[0]),
    )
    geometry_inputs = iteration_geometry_inputs(
        prepared.tensors,
        prepared.torsion_permutations,
        config.model.Z_prime,
    )
    selection = resolve_triton_blocks(
        geometry_inputs.tensors,
        restraint_inputs=prepared.restraint_inputs,
        asymmetric_frac_coords=None,
        triton_block_s=int(settings.triton_block_s),
        triton_block_mode=str(settings.triton_block_mode),
        intensity_triton_blocks=str(settings.intensity_triton_blocks),
        fast_trig=fast_trig,
        atom_major=prepared.prefer_atom_major,
        cache_dir=cache_dir,
        force_refresh=force_refresh,
    )
    return selection


def _triton_fallback_messages(selection: TritonBlockSelection) -> tuple[str, ...]:
    """Return one concise warning for CUDA kernel block fallback results, if any."""
    reasons: list[str] = []
    for result in selection.results.values():
        if result.provenance.source is not TuningSource.FALLBACK:
            continue
        reason = (
            result.provenance.fallback_reason
            or "automatic CUDA kernel block tuning unavailable"
        )
        if reason not in reasons:
            reasons.append(reason)
    if not reasons:
        return ()
    return (
        "CUDA kernel block auto-tuning fell back to tested defaults: "
        + "; ".join(reasons),
    )


def _report_phase(reporter: Reporter | None, phase: str) -> None:
    """Forward a tuning phase transition when the reporter provides the hook."""
    if reporter is None:
        return
    hook = getattr(reporter, "phase", None)
    if callable(hook):
        hook(phase)


def _warn(reporter: Reporter | None, message: str) -> None:
    """Send a non-fatal warning to the reporter or fall back to logging."""
    if reporter is None:
        logger.warning("%s", message)
        return
    reporter.warn(message)


@contextmanager
def _preserve_rng_state() -> Iterator[None]:
    """Preserve Python, NumPy and PyTorch random state across tuning preparation."""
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


def _finite_or_none(value: float | None) -> float | None:
    """Return a finite float or None so summaries never contain NaN or infinity."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _probe_triton_summary(particle: ParticleTuningResult) -> dict[str, Any] | None:
    """Return the CUDA kernel block configuration used during particle probing."""
    if (
        particle.probe_triton_block_s is None
        and particle.probe_intensity_blocks is None
        and particle.probe_fast_trig is None
    ):
        return None
    return {
        "triton_block_s": particle.probe_triton_block_s,
        "intensity_blocks": (
            None
            if particle.probe_intensity_blocks is None
            else list(particle.probe_intensity_blocks)
        ),
        "fast_trig": particle.probe_fast_trig,
    }


def _triton_config_matches(
    probe_triton: Mapping[str, Any] | None, run_triton: Mapping[str, Any]
) -> bool | None:
    """Return whether the probe-time and run-resolved CUDA kernel configs match."""
    if probe_triton is None:
        return None
    return (
        probe_triton.get("triton_block_s") == run_triton.get("triton_block_s")
        and probe_triton.get("intensity_blocks") == run_triton.get("intensity_blocks")
        and probe_triton.get("fast_trig") == run_triton.get("fast_trig")
    )


def _measurement_to_dict(
    measurement: CandidateMeasurement | None,
) -> dict[str, Any] | None:
    """Return a strict-JSON summary for one candidate measurement."""
    if measurement is None:
        return None
    return {
        "candidate": int(measurement.candidate),
        "throughput": _finite_or_none(measurement.throughput),
        "step_time_seconds": _finite_or_none(measurement.step_time_seconds),
        "predicted_iteration_seconds": _finite_or_none(
            measurement.predicted_iteration_seconds
        ),
        "peak_memory_bytes": measurement.peak_memory_bytes,
        "sample_count": measurement.sample_count,
        "step_time_mad_seconds": _finite_or_none(measurement.step_time_mad_seconds),
        "step_time_range_seconds": _finite_or_none(measurement.step_time_range_seconds),
        "succeeded": bool(measurement.succeeded),
        "failure_reason": measurement.failure_reason,
    }


def _measurements_summary(
    measurements: tuple[CandidateMeasurement, ...],
) -> dict[str, Any]:
    """Return compact counts and candidate details for a measurement sequence."""
    succeeded = sum(1 for item in measurements if item.succeeded)
    return {
        "count": len(measurements),
        "succeeded": succeeded,
        "failed": len(measurements) - succeeded,
        "candidates": [_measurement_to_dict(item) for item in measurements],
    }


def _triton_result_to_dict(result: TritonBlockTuningResult) -> dict[str, Any]:
    """Return a strict-JSON provenance summary for one Triton kernel family."""
    selected_step = (
        None
        if result.selected_measurement is None
        else result.selected_measurement.step_time_seconds
    )
    return {
        "kernel": result.kernel,
        "block_sizes": {
            str(name): int(value) for name, value in result.block_sizes.items()
        },
        "source": result.provenance.source.value,
        "requested_mode": result.provenance.requested_mode,
        "cache_key": result.provenance.cache_key,
        "cache_age_seconds": _finite_or_none(result.provenance.cache_age_seconds),
        "fallback_reason": result.provenance.fallback_reason,
        "selected_candidate": result.selected_candidate,
        "selected_step_seconds": _finite_or_none(selected_step),
        "predicted_step_seconds": _finite_or_none(result.predicted_step_seconds),
        "predicted_iteration_seconds": _finite_or_none(
            result.predicted_iteration_seconds
        ),
        "predicted_throughput": _finite_or_none(result.predicted_throughput),
        "measurements": _measurements_summary(result.measurements),
    }


__all__ = [
    "RunTuningResolution",
    "prepare_tuning_for_request",
    "resolve_run_tuning",
]
