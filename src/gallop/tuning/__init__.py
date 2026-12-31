"""Shared pure-Python tuning records, selection helpers, cache and fingerprints.

This package has no pydantic, PyTorch, Triton, configuration or UI imports so
particle-count throughput tuning and Triton block-size tuning can share its
result records and selection/cache primitives on CPU-only paths.
"""

from gallop.tuning.cache import (
    TUNING_CACHE_SCHEMA_VERSION,
    TuningCache,
    TuningCacheEntry,
    cache_key_for,
)
from gallop.tuning.fingerprint import canonical_json, payload_fingerprint
from gallop.tuning.results import (
    CandidateMeasurement,
    ParticleTuningResult,
    TritonBlockTuningResult,
    TuningProvenance,
    TuningSource,
)
from gallop.tuning.selection import (
    DEFAULT_PLATEAU_TOLERANCE,
    MIN_SELECTION_SAMPLES,
    SELECTION_ALGORITHM_VERSION,
    derive_swarm_count,
    predict_iteration_seconds,
    round_particles_to_swarm_size_multiple,
    select_plateau_candidate,
)

__all__ = [
    "CandidateMeasurement",
    "DEFAULT_PLATEAU_TOLERANCE",
    "MIN_SELECTION_SAMPLES",
    "ParticleTuningResult",
    "SELECTION_ALGORITHM_VERSION",
    "TUNING_CACHE_SCHEMA_VERSION",
    "TritonBlockTuningResult",
    "TuningCache",
    "TuningCacheEntry",
    "TuningProvenance",
    "TuningSource",
    "cache_key_for",
    "canonical_json",
    "derive_swarm_count",
    "payload_fingerprint",
    "predict_iteration_seconds",
    "round_particles_to_swarm_size_multiple",
    "select_plateau_candidate",
]
