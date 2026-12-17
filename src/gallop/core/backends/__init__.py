"""Public backend capability and selection interface.

Triton imports live only in the backend modules, never in this package
initialiser.
"""

from .cache import active_run_cache, run_cache_scope
from .selector import (
    Backend,
    BackendChoice,
    BackendUnavailableError,
    FUSED_DISABLED_REASON,
    TRITON_UNAVAILABLE_REASON,
    chain_capable,
    chain_unavailable_reason,
    compile_capable,
    compile_unavailable_reason,
    intensities_capable,
    intensities_unavailable_reason,
    parse_backend,
    resolve_chain_backend,
    resolve_chain_capability,
    resolve_intensity_backend,
    resolve_restraint_backend,
    restraint_capable,
    restraint_unavailable_reason,
    triton_available,
)

__all__ = [
    "Backend",
    "active_run_cache",
    "BackendChoice",
    "BackendUnavailableError",
    "FUSED_DISABLED_REASON",
    "TRITON_UNAVAILABLE_REASON",
    "chain_capable",
    "chain_unavailable_reason",
    "compile_capable",
    "compile_unavailable_reason",
    "intensities_capable",
    "intensities_unavailable_reason",
    "parse_backend",
    "resolve_chain_backend",
    "resolve_chain_capability",
    "resolve_intensity_backend",
    "resolve_restraint_backend",
    "restraint_capable",
    "restraint_unavailable_reason",
    "run_cache_scope",
    "triton_available",
]
