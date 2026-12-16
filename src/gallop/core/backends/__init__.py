"""Public backend capability and selection interface.

Triton imports live only in the two backend modules, never in this package
initialiser.
"""

from .cache import active_run_cache, run_cache_scope
from .selector import (
    Backend,
    BackendChoice,
    BackendUnavailableError,
    chain_capable,
    chain_unavailable_reason,
    compile_capable,
    compile_unavailable_reason,
    intensities_capable,
    intensities_unavailable_reason,
    parse_backend,
    resolve_chain_backend,
    resolve_intensity_backend,
)

__all__ = [
    "Backend",
    "active_run_cache",
    "BackendChoice",
    "BackendUnavailableError",
    "chain_capable",
    "chain_unavailable_reason",
    "compile_capable",
    "compile_unavailable_reason",
    "intensities_capable",
    "intensities_unavailable_reason",
    "parse_backend",
    "resolve_chain_backend",
    "resolve_intensity_backend",
    "run_cache_scope",
]
