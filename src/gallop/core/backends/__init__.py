"""Public backend capability and selection interface.

Triton imports live only in the two backend modules, never in this package
initialiser.
"""

from .selector import (
    Backend,
    BackendChoice,
    BackendUnavailableError,
    _is_cuda,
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
    "BackendChoice",
    "BackendUnavailableError",
    "_is_cuda",
    "chain_capable",
    "chain_unavailable_reason",
    "compile_capable",
    "compile_unavailable_reason",
    "intensities_capable",
    "intensities_unavailable_reason",
    "parse_backend",
    "resolve_chain_backend",
    "resolve_intensity_backend",
]
