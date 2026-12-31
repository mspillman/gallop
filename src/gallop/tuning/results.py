"""Shared result, measurement and provenance records for tuning layers.

Particle-count tuning and Triton block-size tuning both report measured
candidates, a resolved selection and provenance describing whether the value
came from a default, manual override, cache, fresh probe or fallback. These
records keep the two layers independent of pydantic, PyTorch and Triton.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum


class TuningSource(StrEnum):
    """How a resolved tuning value was obtained."""

    DEFAULT = "default"
    MANUAL = "manual"
    CACHE = "cache"
    PROBE = "probe"
    FALLBACK = "fallback"


def _validate_optional_positive_seconds(name: str, value: float | None) -> None:
    """Validate an optional positive finite duration in seconds."""
    if value is not None and (not math.isfinite(value) or value <= 0.0):
        raise ValueError(f"{name} must be positive and finite when supplied")


def _validate_optional_nonnegative_seconds(name: str, value: float | None) -> None:
    """Validate an optional non-negative finite duration in seconds."""
    if value is not None and (not math.isfinite(value) or value < 0.0):
        raise ValueError(f"{name} must be non-negative and finite when supplied")


def _validate_optional_memory_bytes(value: int | None) -> None:
    """Validate an optional peak memory measurement in bytes."""
    if value is not None and value < 0:
        raise ValueError("peak_memory_bytes must be non-negative when supplied")


@dataclass(frozen=True, slots=True)
class CandidateMeasurement:
    """One measured tuning candidate, successful or failed.

    Attributes:
        candidate: Candidate numeric value: total particle count for
            particle-count tuning or block size for Triton block tuning.
        throughput: Measured throughput in candidate units per second
            (particles per second for particle-count tuning or samples/calls per
            second for block tuning). Ignored when ``succeeded`` is False.
        step_time_seconds: Optional measured local-step or kernel-call duration.
        predicted_iteration_seconds: Optional predicted
            local-optimisation-phase time (``n_LO_iters * median_step``) when
            derived from a local-step measurement.
        peak_memory_bytes: Optional peak memory observed during the probe.
        sample_count: Number of valid timed samples behind the measurement.
        step_time_mad_seconds: Optional median absolute deviation of timed steps.
        step_time_range_seconds: Optional max-minus-min range of timed steps.
        succeeded: Whether the candidate completed timing without error.
        failure_reason: Error description for failed candidates; None on
            successful measurements.
    """

    candidate: int
    throughput: float
    step_time_seconds: float | None = None
    predicted_iteration_seconds: float | None = None
    peak_memory_bytes: int | None = None
    sample_count: int | None = None
    step_time_mad_seconds: float | None = None
    step_time_range_seconds: float | None = None
    succeeded: bool = True
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        """Validate candidate value, timing values and failure invariants."""
        if self.candidate <= 0:
            raise ValueError("candidate must be a positive integer")
        if self.succeeded:
            if not math.isfinite(self.throughput) or self.throughput <= 0.0:
                raise ValueError(
                    "successful measurements require positive finite throughput"
                )
            if self.failure_reason is not None:
                raise ValueError(
                    "successful measurements must not carry a failure reason"
                )
        elif not self.failure_reason:
            raise ValueError("failed measurements require a failure reason")
        _validate_optional_positive_seconds("step_time_seconds", self.step_time_seconds)
        _validate_optional_positive_seconds(
            "predicted_iteration_seconds", self.predicted_iteration_seconds
        )
        _validate_optional_memory_bytes(self.peak_memory_bytes)
        if self.sample_count is not None and (
            isinstance(self.sample_count, bool) or self.sample_count <= 0
        ):
            raise ValueError("sample_count must be a positive integer when supplied")
        _validate_optional_nonnegative_seconds(
            "step_time_mad_seconds", self.step_time_mad_seconds
        )
        _validate_optional_nonnegative_seconds(
            "step_time_range_seconds", self.step_time_range_seconds
        )

    @classmethod
    def failed(
        cls,
        candidate: int,
        reason: str,
        *,
        peak_memory_bytes: int | None = None,
    ) -> CandidateMeasurement:
        """Create a failed measurement with zero throughput and a reason.

        Args:
            candidate: Candidate value that failed.
            reason: Non-empty description of the failure (for example OOM or a
                kernel launch error).
            peak_memory_bytes: Optional peak memory observed before failure.

        Returns:
            Failed measurement ignored by selection helpers.
        """
        return cls(
            candidate=candidate,
            throughput=0.0,
            peak_memory_bytes=peak_memory_bytes,
            succeeded=False,
            failure_reason=reason,
        )


@dataclass(frozen=True, slots=True)
class TuningProvenance:
    """Origin and cache/fallback context for a resolved tuning result.

    Attributes:
        source: How the tuning value was resolved.
        cache_key: Canonical cache key used for the lookup or write, if any.
        cache_age_seconds: Age of a cache entry when read, if known.
        fallback_reason: Reason a probe, cache entry or override could not be
            used and a fallback value was selected.
        requested_mode: Requested tuning mode label for run provenance, if
            provided by the caller.
    """

    source: TuningSource
    cache_key: str | None = None
    cache_age_seconds: float | None = None
    fallback_reason: str | None = None
    requested_mode: str | None = None

    def __post_init__(self) -> None:
        """Validate source-dependent provenance fields."""
        if not isinstance(self.source, TuningSource):
            raise ValueError("source must be a TuningSource value")
        _validate_optional_nonnegative_seconds(
            "cache_age_seconds", self.cache_age_seconds
        )
        if self.cache_key is not None and not self.cache_key:
            raise ValueError("cache_key must be non-empty when supplied")
        if self.fallback_reason is not None and not self.fallback_reason:
            raise ValueError("fallback_reason must be non-empty when supplied")
        if self.source is TuningSource.FALLBACK and not self.fallback_reason:
            raise ValueError("fallback provenance requires a fallback_reason")


@dataclass(frozen=True, slots=True)
class ParticleTuningResult:
    """Resolved particle-count tuning result for one run context.

    Attributes:
        selected_particles: Resolved total particle count.
        provenance: How the count was resolved.
        selected_measurement: Measurement for the selected candidate, if the
            count came from a probe.
        measurements: All candidate measurements collected during the probe.
        predicted_iteration_seconds: Predicted local-optimisation-phase time
            (``n_LO_iters * median_step_seconds``) for the selected count, if
            modelled.
        predicted_throughput: Measured per-local-step particles per second for
            the selected count, consistent with the selected candidate
            measurement, if modelled.
        peak_memory_bytes: Estimated or measured peak memory for the selected
            count, if known.
        n_swarms: Resolved number of PSO swarms for the selected population.
            Automatic population tuning keeps ``selected_swarm_size`` fixed and
            chooses this swarm count.
        selected_swarm_size: Fixed particles per swarm for the selected
            population; ``selected_particles == n_swarms * selected_swarm_size``.
        stop_reason: Why a particle probe sweep stopped, if it probed.
        probe_elapsed_seconds: Wall-clock duration of a particle probe sweep,
            if it probed.
        probe_triton_block_s: Sample block size used while probing, if probed.
        probe_intensity_blocks: Intensity CUDA kernel block tuple used while
            probing, if probed.
        probe_fast_trig: Intensity fast-trig mode used while probing, if probed.
    """

    selected_particles: int
    provenance: TuningProvenance
    selected_measurement: CandidateMeasurement | None = None
    measurements: tuple[CandidateMeasurement, ...] = ()
    predicted_iteration_seconds: float | None = None
    predicted_throughput: float | None = None
    peak_memory_bytes: int | None = None
    n_swarms: int | None = None
    selected_swarm_size: int | None = None
    stop_reason: str | None = None
    probe_elapsed_seconds: float | None = None
    probe_triton_block_s: int | None = None
    probe_intensity_blocks: tuple[int, int, int, int] | None = None
    probe_fast_trig: bool | None = None

    def __post_init__(self) -> None:
        """Validate positive counts, timing estimates and swarm consistency."""
        if self.selected_particles <= 0:
            raise ValueError("selected_particles must be a positive integer")
        if self.n_swarms is not None:
            if self.n_swarms <= 0:
                raise ValueError("n_swarms must be a positive integer when supplied")
            if self.selected_particles % self.n_swarms != 0:
                raise ValueError(
                    "selected_particles must be a multiple of n_swarms when supplied"
                )
        if self.selected_swarm_size is not None:
            if self.selected_swarm_size <= 0:
                raise ValueError(
                    "selected_swarm_size must be a positive integer when supplied"
                )
            if (
                self.n_swarms is not None
                and self.selected_swarm_size * self.n_swarms != self.selected_particles
            ):
                raise ValueError(
                    "selected_swarm_size * n_swarms must equal selected_particles"
                )
        _validate_optional_positive_seconds(
            "predicted_iteration_seconds", self.predicted_iteration_seconds
        )
        _validate_optional_positive_seconds(
            "predicted_throughput", self.predicted_throughput
        )
        _validate_optional_memory_bytes(self.peak_memory_bytes)
        if self.stop_reason is not None and not self.stop_reason:
            raise ValueError("stop_reason must be non-empty when supplied")
        _validate_optional_nonnegative_seconds(
            "probe_elapsed_seconds", self.probe_elapsed_seconds
        )
        if self.probe_triton_block_s is not None and (
            isinstance(self.probe_triton_block_s, bool)
            or self.probe_triton_block_s <= 0
        ):
            raise ValueError(
                "probe_triton_block_s must be a positive integer when supplied"
            )
        if self.probe_intensity_blocks is not None:
            if len(self.probe_intensity_blocks) != 4 or any(
                isinstance(value, bool) or value <= 0
                for value in self.probe_intensity_blocks
            ):
                raise ValueError(
                    "probe_intensity_blocks must contain four positive integers"
                )


@dataclass(frozen=True, slots=True)
class TritonBlockTuningResult:
    """Resolved Triton block-size tuning result for one kernel tuning run.

    Attributes:
        block_sizes: Resolved block parameters keyed by kernel parameter name,
            for example ``{"triton_block_s": 128}`` or a mapping of intensity
            kernel block constants.
        provenance: How the block sizes were resolved.
        kernel: Optional kernel family or tuning scope identifier.
        selected_candidate: Candidate value chosen by plateau selection, if
            any.
        selected_measurement: Measurement for the selected candidate, if the
            value came from a probe.
        measurements: All candidate measurements collected during tuning.
        predicted_step_seconds: Predicted or measured per-step kernel time, if
            known.
        predicted_iteration_seconds: Predicted full-iteration time for the
            resolved block configuration, if modelled.
        predicted_throughput: Predicted throughput in candidate units per
            second, if modelled.
    """

    block_sizes: Mapping[str, int]
    provenance: TuningProvenance
    kernel: str | None = None
    selected_candidate: int | None = None
    selected_measurement: CandidateMeasurement | None = None
    measurements: tuple[CandidateMeasurement, ...] = ()
    predicted_step_seconds: float | None = None
    predicted_iteration_seconds: float | None = None
    predicted_throughput: float | None = None

    def __post_init__(self) -> None:
        """Validate block sizes, kernel identity and optional timing fields."""
        if not self.block_sizes:
            raise ValueError("block_sizes must contain at least one resolved size")
        normalised: dict[str, int] = {}
        for name, value in self.block_sizes.items():
            if not isinstance(name, str) or not name:
                raise ValueError("block size names must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"block size for {name!r} must be a positive integer")
            normalised[name] = value
        object.__setattr__(self, "block_sizes", normalised)
        if self.kernel is not None and not self.kernel:
            raise ValueError("kernel must be non-empty when supplied")
        if self.selected_candidate is not None and self.selected_candidate <= 0:
            raise ValueError("selected_candidate must be positive when supplied")
        _validate_optional_positive_seconds(
            "predicted_step_seconds", self.predicted_step_seconds
        )
        _validate_optional_positive_seconds(
            "predicted_iteration_seconds", self.predicted_iteration_seconds
        )
        _validate_optional_positive_seconds(
            "predicted_throughput", self.predicted_throughput
        )
