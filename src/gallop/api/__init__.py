"""Public orchestration, result and multi-GPU API helpers."""

from gallop.api import multigpu, results
from gallop.api.results import RunResult, run_settings_to_settings

__all__ = [
    "RunResult",
    "multigpu",
    "results",
    "run_settings_to_settings",
]
